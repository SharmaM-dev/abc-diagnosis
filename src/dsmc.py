import argparse
import glob
import hashlib
import os
import pickle as pkl
import random
import time

import numpy as np
import pandas as pd
from pyabc import ABCSMC
from pyabc.parameters import Parameter
from pyabc.random_variables import DistributionBase
from pyabc.sampler import SingleCoreSampler
from pyabc.transition import Transition
from scipy.stats import dirichlet, multivariate_normal



# Shared helpers
OLB_CLASSES = ["OSCC", "atrophic_glossitis", "oral_mucocele"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def find_class_file(data_dir: str, cls: str, kind: str) -> str:
    """Locate the embedding file for a class; kind is 'generated' or 'patient'.

    Matching is case-insensitive and treats spaces and underscores alike.
    """
    suffix = {
        "generated": "generated_data_embeddings.pkl",
        "patient": "patient_desc_embeddings.pkl",
    }[kind]

    def norm(s):
        return s.lower().replace(" ", "_")

    prefix = norm(cls)
    candidates = glob.glob(os.path.join(data_dir, "*.pkl"))
    hits = [f for f in candidates
            if norm(os.path.basename(f)).startswith(prefix)
            and norm(os.path.basename(f)).endswith(suffix)]
    if not hits:
        raise FileNotFoundError(
            f"No {kind} embeddings for class '{cls}' in {data_dir} "
            f"(expected '{cls}_{suffix}')."
        )
    hits.sort(key=os.path.getmtime, reverse=True)
    return hits[0]


def load_class_embeddings(data_dir: str, classes):
    """Return (generated_pools, observed) dictionaries keyed by class name."""
    generated, observed = {}, {}
    for c in classes:
        with open(find_class_file(data_dir, c, "generated"), "rb") as f:
            generated[c] = np.asarray(pkl.load(f), dtype=np.float64)
        with open(find_class_file(data_dir, c, "patient"), "rb") as f:
            observed[c] = np.asarray(pkl.load(f), dtype=np.float64)
        print(f"[load] {c}: generated {generated[c].shape}, observed {observed[c].shape}")
    return generated, observed


def cosine_distance(x, y):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x = x / (np.linalg.norm(x) + 1e-12)
    y = y / (np.linalg.norm(y) + 1e-12)
    return 1.0 - float(np.dot(x, y))


def entropy_bits(p) -> float:
    p = np.clip(np.asarray(p, dtype=float).ravel(), 1e-15, 1.0)
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def weighted_quantile(values, quantiles, weights):
    v = np.asarray(values, dtype=float).ravel()
    w = np.clip(np.asarray(weights, dtype=float).ravel(), 0.0, None)
    order = np.argsort(v)
    v, w = v[order], w[order]
    if w.sum() <= 0:
        return np.quantile(v, quantiles)
    cdf = np.cumsum(w / w.sum())
    return np.interp(quantiles, cdf, v)


def multiclass_brier(y_true, P) -> float:
    """Mean over cases of sum_k (p_k - 1[y = k])^2."""
    P = np.asarray(P, dtype=float)
    onehot = np.eye(P.shape[1])[np.asarray(y_true, dtype=int)]
    return float(np.mean(np.sum((P - onehot) ** 2, axis=1)))


def top_label_ece(y_true, P, n_bins: int = 10) -> float:
    """Top-label ECE with equal-width bins; the first bin is closed on both ends."""
    P = np.asarray(P, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, n = 0.0, len(conf)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.sum() / n * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate(y_true, P, class_names, n_bins: int = 10) -> pd.DataFrame:
    """Accuracy, macro-F1, multiclass Brier, top-label ECE, OvR AUROC, mean entropy."""
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    P = np.clip(np.asarray(P, dtype=float), 1e-15, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = P.argmax(axis=1)
    try:
        auc = float(roc_auc_score(np.eye(len(class_names))[y_true], P,
                                  multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return pd.DataFrame([{
        "n_cases": len(y_true),
        "n_classes": len(class_names),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "brier": multiclass_brier(y_true, P),
        f"ece_{n_bins}bins": top_label_ece(y_true, P, n_bins),
        "auroc_ovr_macro": auc,
        "mean_entropy_bits": float(np.mean([entropy_bits(p) for p in P])),
    }])


def _softmax(z):
    e = np.exp(z - np.max(z))
    return e / e.sum()


class DirichletPrior(DistributionBase):
    def __init__(self, alpha):
        self.alpha = np.asarray(alpha, dtype=float)
        self.K = len(self.alpha)
        self._dist = dirichlet(self.alpha)

    def rvs(self, *args, **kwargs):
        p = self._dist.rvs(1)[0]
        return Parameter(**{f"prob{i}": float(p[i]) for i in range(self.K)})

    def pdf(self, x):
        p = np.array([x[f"prob{i}"] for i in range(self.K)], dtype=float)
        if not np.isfinite(p).all():
            return 0.0
        p = np.clip(p, 1e-15, None)
        return float(self._dist.pdf(p / p.sum()))


class LogisticNormalTransition(Transition):
    """Perturbs a resampled particle by Gaussian noise in centred log-ratio space."""

    def __init__(self, K, sigma=0.35, seed=None):
        self.K, self.sigma = K, float(sigma)
        self.rng = np.random.default_rng(seed)

    def fit(self, X: pd.DataFrame, w: np.ndarray) -> None:
        P = np.clip(X[[f"prob{i}" for i in range(self.K)]].to_numpy(dtype=float), 1e-15, None)
        P = P / P.sum(axis=1, keepdims=True)
        Z = np.log(P)
        self._Z = Z - Z.mean(axis=1, keepdims=True)
        self._w = np.asarray(w, dtype=float) / np.sum(w)
        self._normal = multivariate_normal(mean=np.zeros(self.K), cov=self.sigma ** 2 * np.eye(self.K))

    def rvs_single(self) -> Parameter:
        z = self._Z[self.rng.choice(len(self._Z), p=self._w)]
        p = _softmax(z + self.rng.normal(0.0, self.sigma, size=self.K))
        return Parameter(**{f"prob{i}": float(p[i]) for i in range(self.K)})

    def _pdf_single(self, p):
        p = np.asarray(p, dtype=float)
        if not np.isfinite(p).all():
            return 0.0
        p = np.clip(p, 1e-15, None)
        z = np.log(p / p.sum())
        z = z - z.mean()
        return float(np.dot(self._w, self._normal.pdf(z - self._Z)) + 1e-300)

    def pdf(self, x):
        cols = [f"prob{i}" for i in range(self.K)]
        if isinstance(x, pd.DataFrame):
            return np.array([self._pdf_single(r) for r in x[cols].to_numpy(dtype=float)])
        return self._pdf_single([x[c] for c in cols])


def make_mixture_simulator(pools, classes, samples_per_class=5, common_random=True, seed_precision=6):
    """theta -> theta-weighted mixture of per-class means of M cached embeddings."""
    classes = list(classes)
    K = len(classes)
    unit_pools = {c: pools[c] / (np.linalg.norm(pools[c], axis=1, keepdims=True) + 1e-12) for c in classes}

    def simulate(parameters):
        theta = np.clip(np.array([parameters[f"prob{i}"] for i in range(K)], dtype=float), 1e-15, None)
        theta = theta / theta.sum()
        if common_random:
            key = repr(tuple(np.round(theta, seed_precision))).encode("utf-8")
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
        else:
            rng = np.random.default_rng()
        means = np.stack([
            unit_pools[c][rng.choice(len(unit_pools[c]), size=samples_per_class, replace=True)].mean(axis=0)
            for c in classes
        ])
        return {"y_hat": theta @ means}

    return simulate


def distance(sim, obs):
    return cosine_distance(sim["y_hat"], obs["y"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="per-class embedding cache for one simulator LLM")
    ap.add_argument("--classes", nargs="+", default=OLB_CLASSES)
    ap.add_argument("--alpha", type=float, nargs="+", default=None,
                    help="Dirichlet prior over --classes (default: all ones)")
    ap.add_argument("--population_size", type=int, default=100)
    ap.add_argument("--populations", type=int, default=8)
    ap.add_argument("--samples_per_class", type=int, default=5, help="M in the paper")
    ap.add_argument("--no_common_random", action="store_true")
    ap.add_argument("--seed_precision", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.35, help="logistic-normal kernel scale")
    ap.add_argument("--ece_bins", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="max cases per class (for quick checks)")
    ap.add_argument("--out_dir", default="results/dsmc")
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)
    classes, K = list(args.classes), len(args.classes)
    alpha = np.ones(K) if args.alpha is None else np.asarray(args.alpha, dtype=float)
    if len(alpha) != K:
        raise ValueError("--alpha must have one entry per class")

    pools, observed = load_class_embeddings(args.data_dir, classes)
    abc = ABCSMC(
        make_mixture_simulator(pools, classes, args.samples_per_class,
                               not args.no_common_random, args.seed_precision),
        DirichletPrior(alpha), distance,
        population_size=args.population_size,
        transitions=LogisticNormalTransition(K, sigma=args.sigma, seed=args.seed + 123),
        sampler=SingleCoreSampler(),
    )
    db = "sqlite:///" + os.path.abspath(os.path.join(args.out_dir, "dsmc.db"))
    cols = [f"prob{i}" for i in range(K)]

    rows, particles = [], []
    for true_idx, true_cls in enumerate(classes):
        cases = observed[true_cls] if args.limit is None else observed[true_cls][: args.limit]
        for sid, y_obs in enumerate(cases):
            t0 = time.perf_counter()
            abc.new(db, {"y": y_obs})
            history = abc.run(max_nr_populations=args.populations)
            wall = time.perf_counter() - t0

            df, w = history.get_distribution(m=0, t=history.max_t)
            w = np.asarray(w, dtype=float) / np.sum(w)
            P = np.clip(df[cols].to_numpy(dtype=float), 1e-15, 1.0)
            P = P / P.sum(axis=1, keepdims=True)
            mean = w @ P
            mean = mean / mean.sum()

            row = {"true_class": true_cls, "true_idx": true_idx, "sample_id": sid,
                   "pred_class": classes[int(np.argmax(mean))],
                   "entropy_bits": entropy_bits(mean),
                   "expected_entropy_bits": float(w @ (-np.sum(P * np.log2(P), axis=1))),
                   "populations_run": history.max_t + 1,
                   "n_simulations": int(history.total_nr_simulations),
                   "wall_time_sec": wall}
            for k, c in enumerate(classes):
                lo, hi = weighted_quantile(P[:, k], [0.025, 0.975], w)
                row[f"p_{c}"], row[f"{c}_ci2p5"], row[f"{c}_ci97p5"] = mean[k], lo, hi
            rows.append(row)
            particles.append(pd.DataFrame({"true_class": true_cls, "sample_id": sid,
                                           "weight": w, **{c: P[:, k] for k, c in enumerate(classes)}}))
            print(f"[{true_cls} #{sid}] -> {row['pred_class']}  mean={np.round(mean, 3)}  {wall:.1f}s")

            pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "dsmc_posteriors.csv"), index=False)

    pd.concat(particles).to_csv(os.path.join(args.out_dir, "dsmc_particles.csv"), index=False)
    res = pd.DataFrame(rows)
    metrics = evaluate(res["true_idx"].to_numpy(), res[[f"p_{c}" for c in classes]].to_numpy(),
                       classes, n_bins=args.ece_bins)
    metrics["mean_wall_time_sec"] = res["wall_time_sec"].mean()
    metrics.to_csv(os.path.join(args.out_dir, "dsmc_metrics.csv"), index=False)
    print("\n" + metrics.to_string(index=False))


if __name__ == "__main__":
    main()
