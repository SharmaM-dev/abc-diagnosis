"""M-SMC on all 669 MultiCare case reports with the settings of the main results (pyabc sampler, 100 particles,
3 populations, uniform prior, cosine distance, discrete jump kernel with p_stay 0.5, one fresh cached simulation per
proposal, all cached simulations of each simulator), for one of three sets of observed embeddings:

  stored        the embeddings file used for the published MultiCare results
  as_published  the same case texts embedded again (multicare_clean_texts_embeddings.npy)
  names_masked  as_published, with the reports whose remaining diagnosis names were masked replaced by their masked version

Usage:  python run_msmc_clean.py stored | as_published | names_masked
Output: results/msmc_<variant>_<simulator>.csv (one row per case report)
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
sys.path.insert(0, HERE)
import run_tests as rt

MODELS = ("mistral", "med42", "qwen", "llama", "alpacare", "orca")
NAMES = ["Asthma", "Cirrhosis", "Diabetic Ketoacidosis", "Encephalitis", "Meningitis", "Pancreatitis", "Tuberculosis"]
K, POP_SIZE, P_STAY, N_POP, SEED = len(NAMES), 100, 0.5, 3, 42
OUT = os.path.join(HERE, "results")


def unit(a):
    a = np.asarray(a, dtype=np.float64)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def observed(variant):
    meta = pd.read_csv(f"{rt.ROOT}/Multicare/observed_data/multicare_full_unbalanced.csv")
    y = meta.class_name.map({c: i for i, c in enumerate(NAMES)}).to_numpy()
    if variant == "stored":
        Z = unit(rt.load(f"{rt.ROOT}/Multicare/observed_data/multicare_full_unbalanced_embeddings_5k.pkl"))
    else:
        tx = pd.read_csv(os.path.join(rt.ROOT, "Multicare", "multicare_clean_texts.csv"), usecols=["observed_row", "variant"])
        E = unit(np.load(os.path.join(rt.ROOT, "Multicare", "multicare_clean_texts_embeddings.npy")))
        assert len(tx) == len(E)
        a = tx[tx.variant == "as_published"]
        Z = E[a.index.to_numpy()][np.argsort(a.observed_row.to_numpy())]
        if variant == "names_masked":
            m = tx[tx.variant == "names_masked"]
            Z[m.observed_row.to_numpy()] = E[m.index.to_numpy()]
    assert Z.shape == (len(meta), 3072), Z.shape
    return Z, y.astype(int)


def job(args):
    variant, model = args
    import pyabc
    from pyabc import ABCSMC
    from pyabc.random_variables import DistributionBase
    from pyabc.sampler import SingleCoreSampler
    from scipy.stats import multinomial
    for name in ("ABC", "ABC.Sampler", "ABC.Epsilon", "ABC.History", "ABC.Distance", "ABC.Population", "ABC.Transition"):
        logging.getLogger(name).setLevel(logging.ERROR)
    np.seterr(all="ignore")
    Z, y = observed(variant)
    pools = [unit(p) for p in rt.load_multicare(MODELS)[2][model]]

    class Prior(DistributionBase):
        def __init__(self):
            self.p = np.ones(K) / K
            self.d = multinomial(n=1, p=self.p)

        def rvs(self, *a, **kw):
            return pyabc.Parameter(class_idx=int(np.argmax(self.d.rvs())))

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
        abc = ABCSMC(model_fn, Prior(), dist, population_size=POP_SIZE,
                     transitions=pyabc.DiscreteJumpTransition(domain=np.arange(K), p_stay=P_STAY), sampler=SingleCoreSampler(check_max_eval=True))
        abc.new("sqlite://", {"y": Z[i]})
        h = abc.run(max_nr_populations=N_POP)
        lab = h.get_distribution(m=0, t=h.max_t)[0]["class_idx"].to_numpy(dtype=int)
        p = np.bincount(lab, minlength=K) / len(lab)
        ep = h.get_all_populations()
        rows.append(dict(variant=variant, simulator=model, observed_row=i, true=int(y[i]), pred=int(p.argmax()), max_prob=float(p.max()),
                         entropy=float(-(p[p > 0] * np.log2(p[p > 0])).sum()), tolerance=float(ep[ep.t == h.max_t].epsilon.iloc[0]),
                         n_simulations=int(h.total_nr_simulations), **{f"p{k}": float(p[k]) for k in range(K)}))
        del abc, h
        if (i + 1) % 200 == 0:
            print(f"  {variant} {model}: {i + 1}/{len(Z)} reports, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"msmc_{variant}_{model}.csv"), index=False)
    print(f"finished {variant} {model}: accuracy {np.mean([r['pred'] == r['true'] for r in rows]):.3f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    variant = sys.argv[1]
    assert variant in ("stored", "as_published", "names_masked")
    os.makedirs(OUT, exist_ok=True)
    with Pool(6) as pool:
        list(pool.imap_unordered(job, [(variant, m) for m in MODELS]))
    print("ALL DONE", variant, flush=True)
