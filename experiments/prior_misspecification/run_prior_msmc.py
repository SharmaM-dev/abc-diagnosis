"""Prior experiment on MultiCare with M-SMC.

For every case report the M-SMC prior is one of
  uniform          1/K for every diagnosis
  true_r<r>        diffuse prior peaked on the true diagnosis: weight r on it, 1 on each other diagnosis, normalised
  wrong_r<r>       the same prior (same entropy) peaked on a wrong diagnosis drawn at random for that report
                   (one fixed draw per report, seed 2026, shared by all r; saved in wrong_class.csv)
  near_r<r>        the same prior peaked on the nearest wrong diagnosis (the look-alike): for each report and simulator,
                   the wrong diagnosis whose N_NEAR closest cached simulations have the smallest mean cosine distance to
                   the case (saved in nearest_wrong_<simulator>.csv)
with r in R_VALUES. For K = 7, r = 1.5, 2, 4, 9 put 0.20, 0.25, 0.40, 0.60 on the peaked diagnosis (uniform: 0.14).

Everything else follows the main results: observed embeddings of the clean MultiCare texts with remaining diagnosis
names masked (multicare-clean, variant names_masked), all cached simulations of each of the six simulators, pyabc
sampler with 100 particles and 3 populations, cosine distance, discrete jump kernel with p_stay 0.5, one fresh
cached simulation per proposal.

Usage:   python run_prior_msmc.py [n_workers]
Output:  results/msmc_<setting>_<simulator>.csv (one row per case report), wrong_class.csv
"""
import logging
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(BASE, "common"))
import run_tests as rt
import run_msmc_clean as mc

MODELS = mc.MODELS
K, POP_SIZE, P_STAY, N_POP, SEED = mc.K, mc.POP_SIZE, mc.P_STAY, mc.N_POP, mc.SEED
R_VALUES = (1.5, 2, 4, 9)
N_NEAR = 10
OUT = os.path.join(HERE, "results")
VARIANT = "names_masked"


def settings():
    s = ["uniform"]
    for r in R_VALUES:
        s += [f"true_r{r:g}", f"wrong_r{r:g}", f"near_r{r:g}"]
    return s


def wrong_classes(y):
    rng = np.random.default_rng(2026)
    return np.array([rng.choice([k for k in range(K) if k != t]) for t in y], dtype=int)


def nearest_wrong(Z, y, pools):
    """Per case: wrong diagnosis whose N_NEAR nearest simulations have the smallest mean cosine distance."""
    D = np.stack([np.sort(1.0 - Z @ P.T, axis=1)[:, :N_NEAR].mean(1) for P in pools], axis=1)   # cases x K
    D[np.arange(len(y)), y] = np.inf
    return D.argmin(1), D


def prior_vector(setting, true_k, wrong_k):
    p = np.ones(K)
    if setting != "uniform":
        centre, r = setting.split("_r")
        p[true_k if centre == "true" else wrong_k] = float(r)
    return p / p.sum()


def job(args):
    setting, model = args
    import pyabc
    from pyabc import ABCSMC
    from pyabc.random_variables import DistributionBase
    from pyabc.sampler import SingleCoreSampler
    for name in ("ABC", "ABC.Sampler", "ABC.Epsilon", "ABC.History", "ABC.Distance", "ABC.Population", "ABC.Transition"):
        logging.getLogger(name).setLevel(logging.ERROR)
    np.seterr(all="ignore")
    Z, y = mc.observed(VARIANT)
    pools = [mc.unit(p) for p in rt.load_multicare(MODELS)[2][model]]
    if setting.startswith("near"):
        wrong, D = nearest_wrong(Z, y, pools)
        pd.DataFrame({"observed_row": np.arange(len(y)), "true": y, "nearest_wrong": wrong,
                      **{f"dist{k}": D[:, k] for k in range(K)}}).to_csv(os.path.join(HERE, f"nearest_wrong_{model}.csv"), index=False)
    else:
        wrong = wrong_classes(y)

    class Prior(DistributionBase):
        def __init__(self, p):
            self.p = p

        def rvs(self, *a, **kw):
            return pyabc.Parameter(class_idx=int(np.random.choice(K, p=self.p)))

        def pdf(self, x):
            return float(self.p[int(x["class_idx"])])

    counter = [0] * K

    def model_fn(par):
        k = int(par["class_idx"])
        z = pools[k][counter[k] % len(pools[k])]
        counter[k] += 1
        return {"data": z}

    def dist(sim, o):
        return 1.0 - float(np.dot(sim["data"], o["y"]))

    np.random.seed(SEED)
    rows, t0 = [], time.time()
    for i in range(len(Z)):
        for k in range(K):
            counter[k] = 0
        prior = prior_vector(setting, int(y[i]), int(wrong[i]))
        abc = ABCSMC(model_fn, Prior(prior), dist, population_size=POP_SIZE,
                     transitions=pyabc.DiscreteJumpTransition(domain=np.arange(K), p_stay=P_STAY),
                     sampler=SingleCoreSampler(check_max_eval=True))
        abc.new("sqlite://", {"y": Z[i]})
        h = abc.run(max_nr_populations=N_POP)
        df, w = h.get_distribution(m=0, t=h.max_t)
        lab = df["class_idx"].to_numpy(dtype=int)
        p = np.bincount(lab, weights=np.asarray(w, dtype=float), minlength=K)
        p = p / p.sum()
        q = np.bincount(lab, minlength=K) / len(lab)
        ep = h.get_all_populations()
        rows.append(dict(setting=setting, simulator=model, observed_row=i, true=int(y[i]), wrong=int(wrong[i]),
                         prior_true=float(prior[y[i]]), prior_wrong=float(prior[wrong[i]]),
                         pred=int(p.argmax()), max_prob=float(p.max()),
                         entropy=float(-(p[p > 0] * np.log2(p[p > 0])).sum()),
                         tolerance=float(ep[ep.t == h.max_t].epsilon.iloc[0]), n_simulations=int(h.total_nr_simulations),
                         **{f"p{k}": float(p[k]) for k in range(K)},
                         **{f"unweighted_p{k}": float(q[k]) for k in range(K)}))
        del abc, h
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"msmc_{setting}_{model}.csv"), index=False)
    acc = np.mean([r["pred"] == r["true"] for r in rows])
    print(f"finished {setting} {model}: accuracy {acc:.3f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.makedirs(OUT, exist_ok=True)
    Z, y = mc.observed(VARIANT)
    pd.DataFrame({"observed_row": np.arange(len(y)), "true": y, "wrong": wrong_classes(y)}).to_csv(
        os.path.join(HERE, "wrong_class.csv"), index=False)
    todo = [(s, m) for s in settings() for m in MODELS
            if not os.path.exists(os.path.join(OUT, f"msmc_{s}_{m}.csv"))]
    print(f"{len(todo)} runs to do", flush=True)
    with Pool(n_workers) as pool:
        list(pool.imap_unordered(job, todo))
    print("ALL DONE", flush=True)
