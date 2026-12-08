"""Summarise the MultiCare prior experiment (run_prior_msmc.py).

Writes summary_per_simulator.csv, summary.csv (mean and range over the six simulators) and prints the summary.
Posterior = importance-weighted final M-SMC population (columns p0..p6).
"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
K = 7


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    return sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any())


def metrics(d, uni):
    P = d[[f"p{k}" for k in range(K)]].to_numpy()
    y, w = d.true.to_numpy(), d.wrong.to_numpy()
    n = np.arange(len(d))
    pt = P[n, y]
    pred = P.argmax(1)
    correct = pred == y
    onehot = np.eye(K)[y]
    u_correct = uni.pred.to_numpy() == y
    weak = uni.max_prob.to_numpy() < 0.9            # cases where the uniform-prior posterior was not near-certain
    return dict(
        accuracy=correct.mean(),
        mean_p_true=pt.mean(),
        nll=-np.log(np.clip(pt, 1e-3, 1)).mean(),
        brier=((P - onehot) ** 2).sum(1).mean(),
        ece10=ece(P.max(1), correct),
        mean_entropy_bits=d.entropy.mean(),
        prior_on_wrong=d.prior_wrong.mean(),
        posterior_on_wrong=P[n, w].mean(),
        predicted_wrong_peak=(pred == w).mean(),
        lost_vs_uniform=(u_correct & ~correct).mean(),
        gained_vs_uniform=(~u_correct & correct).mean(),
        weak_share=weak.mean(),
        accuracy_weak=correct[weak].mean() if weak.any() else np.nan,
        accuracy_strong=correct[~weak].mean(),
    )


def main():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(HERE, "results", "msmc_*.csv"))])
    rows = []
    for (s, m), g in d.groupby(["setting", "simulator"]):
        g = g.sort_values("observed_row").reset_index(drop=True)
        u = d[(d.setting == "uniform") & (d.simulator == m)].sort_values("observed_row").reset_index(drop=True)
        rows.append(dict(setting=s, simulator=m, **metrics(g, u)))
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(HERE, "summary_per_simulator.csv"), index=False)
    order = ["uniform"] + [f"{c}_r{r}" for r in ("1.5", "2", "4", "9") for c in ("true", "wrong", "near")]
    num = [c for c in per.columns if c not in ("setting", "simulator")]
    mean = per.groupby("setting")[num].mean().reindex(order)
    lo = per.groupby("setting")[num].min().reindex(order).add_suffix("_min")
    hi = per.groupby("setting")[num].max().reindex(order).add_suffix("_max")
    out = pd.concat([mean, lo, hi], axis=1)
    out.to_csv(os.path.join(HERE, "summary.csv"))
    show = ["accuracy", "mean_p_true", "nll", "brier", "ece10", "posterior_on_wrong", "prior_on_wrong",
            "predicted_wrong_peak", "lost_vs_uniform", "gained_vs_uniform", "accuracy_weak", "accuracy_strong"]
    pd.set_option("display.width", 250)
    print(mean[show].round(3).to_string())
    print("\naccuracy range over simulators:")
    print(pd.concat([lo["accuracy_min"], hi["accuracy_max"]], axis=1).round(3).to_string())
    u = d[d.setting == "uniform"]
    uw = u[[f"unweighted_p{k}" for k in range(K)]].to_numpy().argmax(1) == u.true.to_numpy()
    print(f"\nuniform, unweighted particle fractions (paper's estimator): accuracy {uw.mean():.3f}; "
          f"weak-evidence share {per[per.setting == 'uniform'].weak_share.mean():.3f}")


if __name__ == "__main__":
    main()
