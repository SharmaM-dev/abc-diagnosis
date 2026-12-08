"""Where does posterior inference add to a centroid? Three offline tests.

All methods use the same simulated embedding pools, a uniform class prior
(unless stated) and no observed labels for tuning: the centroid temperature
and kernel bandwidth are chosen on held-out *simulated* descriptions.

Methods
  centroid   softmax of cosine similarity to the class-mean embedding / T
  kernel     class mean of exp(-rho / h) over the pool (smooth-kernel ABC)
  abc_knn    adaptive-tolerance ABC: accept the K=100 closest simulations
             (per-case tolerance), class rate = (count + 0.5) / (M + 1)

Tests
  0  in-distribution accuracy / Brier / ECE on the original label sets
  1  unfamiliar inputs: OOD cases vs in-distribution cases (OLB, SD)
  2  heterogeneous labels: merge several diagnoses into one label
  3  prevalence priors on MultiCare

Source files are opened read-only. No model or API calls.
"""
import glob
import itertools
import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.environ.get("ABC_EMBEDDINGS", os.path.join(REPO, "data", "embeddings"))  # simulated and observed embeddings (not in the repository)
ELIG = os.path.join(ROOT, "Multicare", "observed-source-group-eligibility.csv")
OUT = os.path.dirname(os.path.abspath(__file__))
SEED, K_ACCEPT = 20261009, 100
GRID = 10 ** np.linspace(-3, 0, 61)


class _Safe(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load(path):
    with open(path, "rb") as f:
        a = np.asarray(_Safe(f).load(), dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def pick(files, keys):
    hits = [f for f in files if any(k in os.path.basename(f).lower() for k in keys)]
    assert len(hits) == 1, (keys, hits)
    return hits[0]


# ---------------------------------------------------------------- metrics
def lse(a, axis=1):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def softmax_log(logits):
    return logits - lse(logits)[:, None]


def metrics(logp, y):
    p = np.exp(logp)
    K = p.shape[1]
    pred = p.argmax(1)
    conf, cor = p.max(1), pred == y
    ece, edges = 0.0, np.linspace(0, 1, 11)
    for b in range(10):
        m = (conf >= edges[b]) & (conf <= edges[b + 1]) if b == 0 else (conf > edges[b]) & (conf <= edges[b + 1])
        if m.any():
            ece += m.mean() * abs(cor[m].mean() - conf[m].mean())
    return dict(accuracy=cor.mean(), brier=np.mean(((p - np.eye(K)[y]) ** 2).sum(1)),
                nll=-np.mean(logp[np.arange(len(y)), y]), ece10=ece)


def entropy_bits(logp):
    p = np.exp(logp)
    return -(p * np.where(p > 0, logp, 0)).sum(1) / np.log(2)


# ---------------------------------------------------------------- methods
class Bank:
    """Balanced inference bank and synthetic-development split for one simulator."""

    def __init__(self, pools, groups=None):
        # pools: list of arrays, one per original class; groups: class -> label id
        rng = np.random.default_rng(SEED)
        n = min(len(p) for p in pools)
        nb = int(0.8 * n)
        groups = list(range(len(pools))) if groups is None else groups
        G = max(groups) + 1
        bank, dev = [[] for _ in range(G)], [[] for _ in range(G)]
        for k, p in enumerate(pools):
            idx = rng.permutation(len(p))[:n]
            bank[groups[k]].append(p[idx[:nb]])
            dev[groups[k]].append(p[idx[nb:]])
        self.bank = [np.concatenate(b) for b in bank]
        self.dev = np.concatenate([np.concatenate(d) for d in dev])
        self.dev_y = np.concatenate([np.full(sum(len(x) for x in d), g) for g, d in enumerate(dev)])
        self.sizes = np.array([len(b) for b in self.bank])
        self.all = np.concatenate(self.bank)
        self.lab = np.concatenate([np.full(len(b), g) for g, b in enumerate(self.bank)])
        c = np.stack([b.mean(0) for b in self.bank])
        self.cent = c / np.linalg.norm(c, axis=1, keepdims=True)
        self.G = G
        self.T = self._tune(lambda z, t: self._centroid(z, t))
        self.h = self._tune(lambda z, t: self._kernel(z, t))

    def _tune(self, f):
        losses = [-np.mean(f(self.dev, t)[np.arange(len(self.dev_y)), self.dev_y]) for t in GRID]
        return float(GRID[int(np.argmin(losses))])

    def _centroid(self, z, T, logprior=None):
        lg = (z @ self.cent.T) / T
        return softmax_log(lg if logprior is None else lg + logprior)

    def _kernel(self, z, h, logprior=None):
        rho = 1.0 - z @ self.all.T
        lg = np.stack([lse(-rho[:, self.lab == g] / h) - np.log(self.sizes[g]) for g in range(self.G)], 1)
        return softmax_log(lg if logprior is None else lg + logprior)

    def predict(self, z, logprior=None):
        sims = z @ self.all.T
        top = np.argpartition(-sims, K_ACCEPT - 1, axis=1)[:, :K_ACCEPT]
        counts = np.stack([(self.lab[top] == g).sum(1) for g in range(self.G)], 1)
        rate = np.log((counts + 0.5) / (self.sizes + 1.0))
        out = {"centroid": self._centroid(z, self.T, logprior),
               "kernel": self._kernel(z, self.h, logprior),
               "abc_knn": softmax_log(rate if logprior is None else rate + logprior)}
        topsims = np.take_along_axis(sims, top, axis=1)
        fit = {"abc_tolerance_needed": 1.0 - topsims.min(1),      # per-case epsilon to accept K
               "nearest_simulation_distance": 1.0 - sims.max(1),
               "centroid_distance": 1.0 - (z @ self.cent.T).max(1)}
        return out, fit


# ---------------------------------------------------------------- data
def load_olb():
    obs_dir = f"{ROOT}/OLB/observed_data/embeddings"
    keys = [("oscc", "squamous"), ("mucocele",), ("glossitis",)]
    of = glob.glob(obs_dir + "/*.pkl")
    Z = [load(pick(of, k)) for k in keys]
    y = np.concatenate([np.full(len(a), i) for i, a in enumerate(Z)])
    pools = {}
    for d in sorted(glob.glob(f"{ROOT}/OLB/simulated_data/embedding/*/")):
        fs = glob.glob(d + "*.pkl")
        pools[os.path.basename(d.rstrip("/"))] = [load(pick(fs, k)) for k in keys]
    ood = load(glob.glob(f"{ROOT}/OOD/OLB/*.pkl")[0])
    return np.concatenate(Z), y, pools, ood, ["OSCC", "Mucocele", "Glossitis"]


def load_sd():
    keys = [("arthritis",), ("bronchial",), ("cervical",), ("dengue",), ("drug",), ("jaundice",)]
    of = glob.glob(f"{ROOT}/SD/observed_data/embeddings/*.pkl")
    Z = [load(pick(of, k)) for k in keys]
    y = np.concatenate([np.full(len(a), i) for i, a in enumerate(Z)])
    pools = {}
    for d in sorted(glob.glob(f"{ROOT}/SD/simulated_data/embeddings/*/")):
        fs = glob.glob(d + "*.pkl")
        pools[os.path.basename(d.rstrip("/"))] = [load(pick(fs, k)) for k in keys]
    ood = load(glob.glob(f"{ROOT}/OOD/SD/*.pkl")[0])
    return np.concatenate(Z), y, pools, ood, ["Arthritis", "Asthma", "Cerv. spond.", "Dengue", "Drug reaction", "Jaundice"]


def load_multicare(models=("mistral", "med42")):
    names = ["Asthma", "Cirrhosis", "Diabetic Ketoacidosis", "Encephalitis", "Meningitis", "Pancreatitis", "Tuberculosis"]
    Z = load(f"{ROOT}/Multicare/observed_data/multicare_full_unbalanced_embeddings_5k.pkl")
    meta = pd.read_csv(f"{ROOT}/Multicare/observed_data/multicare_full_unbalanced.csv")
    elig = pd.read_csv(ELIG)
    assert (elig.case_id.values == meta.case_id.values).all()
    keep = (elig.recommended_eligibility == "eligible for grouped split").to_numpy()
    y = meta.class_name.map({c: i for i, c in enumerate(names)}).to_numpy()
    pools = {}
    for model in models:                      # one mixed-class embedding file and its CSV per simulator
        csv, = glob.glob(f"{ROOT}/Multicare/siumulated_data/CSV/{model}/*.csv")
        pkl, = glob.glob(f"{ROOT}/Multicare/siumulated_data/embeddings/{model}/*.pkl")
        m = pd.read_csv(csv, usecols=["class_name", "status"])
        E = load(pkl)
        assert len(m) == len(E), (model, len(m), len(E))
        ok = (m.status == "ok").to_numpy()
        pools[model] = [E[ok & (m.class_name == c).to_numpy()] for c in names]
    return Z[keep], y[keep], pools, None, names


# ---------------------------------------------------------------- tests
def main():
    rows0, rows1, rows2, rows3 = [], [], [], []
    for ds, loader in [("OLB-300", load_olb), ("SD", load_sd), ("MultiCare", load_multicare)]:
        Z, y, pools, ood, names = loader()
        K = len(names)
        print(f"{ds}: {len(y)} cases, {K} classes, simulators: {list(pools)}")
        for model, P in pools.items():
            bank = Bank(P)
            pred, fit = bank.predict(Z)
            for meth, lp in pred.items():
                rows0.append(dict(dataset=ds, simulator=model, method=meth, n=len(y), **metrics(lp, y)))

            # Test 1: unfamiliar inputs
            if ood is not None:
                pred_o, fit_o = bank.predict(ood)
                lab = np.r_[np.zeros(len(y)), np.ones(len(ood))]
                for meth in pred:
                    h_in, h_out = entropy_bits(pred[meth]), entropy_bits(pred_o[meth])
                    rows1.append(dict(dataset=ds, simulator=model, score=f"entropy[{meth}]", kind="relative",
                                      auroc=roc_auc_score(lab, np.r_[h_in, h_out]),
                                      mean_in=h_in.mean(), mean_ood=h_out.mean(), max_bits=np.log2(K)))
                for s in fit:
                    rows1.append(dict(dataset=ds, simulator=model, score=s, kind="absolute fit",
                                      auroc=roc_auc_score(lab, np.r_[fit[s], fit_o[s]]),
                                      mean_in=fit[s].mean(), mean_ood=fit_o[s].mean(), max_bits=np.nan))

            # Test 2: heterogeneous labels (merge diagnoses into two labels)
            size = K // 2
            for combo in itertools.combinations(range(K), size):
                if K % 2 == 0 and 0 not in combo:
                    continue  # avoid counting complementary splits twice
                groups = [0 if k in combo else 1 for k in range(K)]
                b2 = Bank(P, groups)
                yg = np.array(groups)[y]
                p2, _ = b2.predict(Z)
                for meth, lp in p2.items():
                    rows2.append(dict(dataset=ds, simulator=model, method=meth, split="+".join(names[k] for k in combo),
                                      **metrics(lp, yg)))

            # Test 3: prevalence prior (MultiCare is strongly imbalanced)
            if ds == "MultiCare":
                prev = np.bincount(y, minlength=K) / len(y)
                pp, _ = bank.predict(Z, np.log(prev))
                for meth in pred:
                    for name, lp in [("uniform", pred[meth]), ("prevalence", pp[meth])]:
                        rows3.append(dict(dataset=ds, simulator=model, method=meth, prior=name, **metrics(lp, y)))

    for name, rows in [("test0_in_distribution", rows0), ("test1_unfamiliar_inputs", rows1),
                       ("test2_heterogeneous_labels", rows2), ("test3_prevalence_prior", rows3)]:
        pd.DataFrame(rows).to_csv(f"{OUT}/{name}.csv", index=False)
    json.dump(dict(seed=SEED, k_accept=K_ACCEPT, grid="10**linspace(-3,0,61)",
                   tuning="synthetic development split only; no observed labels"), open(f"{OUT}/settings.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
