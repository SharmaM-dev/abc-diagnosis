
import argparse
import glob
import os
import pickle as pkl
import random
import time

import numpy as np
import pandas as pd
import pyabc
from pyabc import ABCSMC
from pyabc.random_variables import DistributionBase
from pyabc.sampler import SingleCoreSampler
from scipy.stats import multinomial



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


class CategoricalPrior(DistributionBase):
    """Categorical prior over class indices; uniform unless probs are given."""

    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=float) / np.sum(probs)
        self._draw = multinomial(n=1, p=self.probs)

    def rvs(self, *args, **kwargs):
        return pyabc.Parameter(class_idx=int(np.argmax(self._draw.rvs())))

    def pdf(self, x):
        return float(self.probs[int(x["class_idx"])])


class PoolSimulator:
    """Draws cached simulated embeddings for a proposed class.

    'without_replacement' walks through each class pool in order, so every
    simulation within a case is a fresh description; the position is reset
    at the start of each case. 'with_replacement' samples uniformly.
    """

    def __init__(self, pools, classes, mode="without_replacement"):
        self.pools, self.classes, self.mode = pools, list(classes), mode
        self.reset()

    def reset(self):
        self.counter = {c: 0 for c in self.classes}

    def __call__(self, parameters):
        cls = self.classes[int(parameters["class_idx"])]
        pool = self.pools[cls]
        if self.mode == "with_replacement":
            return {"data": pool[np.random.randint(len(pool))]}
        i = self.counter[cls]
        if i >= len(pool):
            raise RuntimeError(f"Simulated pool for '{cls}' exhausted ({len(pool)} descriptions).")
        self.counter[cls] += 1
        return {"data": pool[i]}


def distance(sim, obs):
    return cosine_distance(sim["data"], obs["y"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True, help="per-class embedding cache for one simulator LLM")
    ap.add_argument("--classes", nargs="+", default=OLB_CLASSES)
    ap.add_argument("--prior_probs", type=float, nargs="+", default=None,
                    help="categorical prior over --classes (default: uniform)")
    ap.add_argument("--population_size", type=int, default=100)
    ap.add_argument("--populations", type=int, default=3)
    ap.add_argument("--p_stay", type=float, default=0.5, help="discrete jump kernel stay probability")
    ap.add_argument("--sampling", choices=["without_replacement", "with_replacement"],
                    default="without_replacement")
    ap.add_argument("--posterior", choices=["counts", "weighted"], default="counts",
                    help="estimator used for predictions and metrics; both are always saved")
    ap.add_argument("--ece_bins", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="max cases per class (for quick checks)")
    ap.add_argument("--out_dir", default="results/msmc")
    args = ap.parse_args()

    set_seed(args.seed)
    ensure_dir(args.out_dir)
    classes, K = list(args.classes), len(args.classes)
    probs = np.ones(K) / K if args.prior_probs is None else np.asarray(args.prior_probs, dtype=float)
    if len(probs) != K:
        raise ValueError("--prior_probs must have one entry per class")

    pools, observed = load_class_embeddings(args.data_dir, classes)
    simulator = PoolSimulator(pools, classes, args.sampling)
    db = "sqlite:///" + os.path.abspath(os.path.join(args.out_dir, "msmc.db"))

    rows = []
    for true_idx, true_cls in enumerate(classes):
        cases = observed[true_cls] if args.limit is None else observed[true_cls][: args.limit]
        for sid, y_obs in enumerate(cases):
            t0 = time.perf_counter()
            simulator.reset()
            abc = ABCSMC(
                simulator, CategoricalPrior(probs), distance,
                population_size=args.population_size,
                transitions=pyabc.DiscreteJumpTransition(domain=np.arange(K), p_stay=args.p_stay),
                sampler=SingleCoreSampler(check_max_eval=True),
            )
            abc.new(db, {"y": y_obs})
            history = abc.run(max_nr_populations=args.populations)
            wall = time.perf_counter() - t0

            df, w = history.get_distribution(m=0, t=history.max_t)
            labels = df["class_idx"].to_numpy(dtype=int)
            w = np.asarray(w, dtype=float) / np.sum(w)
            p_counts = np.bincount(labels, minlength=K) / len(labels)
            p_weighted = np.bincount(labels, weights=w, minlength=K)

            row = {"true_class": true_cls, "true_idx": true_idx, "sample_id": sid,
                   "populations_run": history.max_t + 1,
                   "n_simulations": int(history.total_nr_simulations),
                   "wall_time_sec": wall}
            for k, c in enumerate(classes):
                row[f"p_counts_{c}"] = p_counts[k]
                row[f"p_weighted_{c}"] = p_weighted[k]
            p = p_counts if args.posterior == "counts" else p_weighted
            row["pred_class"] = classes[int(np.argmax(p))]
            row["entropy_bits"] = entropy_bits(p)
            rows.append(row)
            print(f"[{true_cls} #{sid}] -> {row['pred_class']}  p={np.round(p, 3)}  {wall:.1f}s")

            pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "msmc_posteriors.csv"), index=False)

    res = pd.DataFrame(rows)
    y = res["true_idx"].to_numpy()
    summary = []
    for est in ("counts", "weighted"):
        P = res[[f"p_{est}_{c}" for c in classes]].to_numpy()
        m = evaluate(y, P, classes, n_bins=args.ece_bins)
        m.insert(0, "posterior", est)
        summary.append(m)
    summary = pd.concat(summary, ignore_index=True)
    summary["mean_wall_time_sec"] = res["wall_time_sec"].mean()
    summary.to_csv(os.path.join(args.out_dir, "msmc_metrics.csv"), index=False)
    print("\n" + summary.to_string(index=False))
    print(f"\nPredictions and metrics use the '{args.posterior}' estimator; both rows are saved.")


if __name__ == "__main__":
    main()
