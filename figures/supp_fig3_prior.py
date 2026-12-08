"""Supplementary Fig. 3: M-SMC with an informative prior on MultiCare (669 case reports, names masked, six simulators).
The prior places weight r on one diagnosis and 1 on each of the other six (r = 1.5, 2, 4, 9; prior mass 0.20-0.60 on the
peaked diagnosis). It is peaked either on the true diagnosis or on a randomly chosen wrong diagnosis (fixed per report).
Posterior = importance-weighted final M-SMC population. Thin lines are individual simulators."""
import os
import numpy as np
import pandas as pd
from nmi_style import *

PRI = os.path.join(os.path.dirname(HERE), "experiments", "prior_misspecification")
per = pd.read_csv(os.path.join(PRI, "summary_per_simulator.csv"))
K = 7
R = {"uniform": 1.0, "1.5": 1.5, "2": 2.0, "4": 4.0, "9": 9.0}


def parse(s):
    if s == "uniform":
        return "uniform", 1.0
    peak, r = s.split("_r")
    return peak, float(r)


per[["peak", "r"]] = per.setting.apply(lambda s: pd.Series(parse(s)))
per["prior_mass"] = per.r / (per.r + K - 1)
per["x"] = np.log(per.r)
uni = per[per.peak == "uniform"]
rows = [uni.assign(peak=p) for p in ("true", "wrong")] + [per[per.peak != "uniform"]]
d = pd.concat(rows).sort_values(["peak", "simulator", "prior_mass"])
for c in ("accuracy", "accuracy_weak", "accuracy_strong", "predicted_wrong_peak", "lost_vs_uniform", "gained_vs_uniform"):
    d[c] = d[c] * 100
d.to_csv(os.path.join(SRC, "supp_fig3_prior.csv"), index=False,
         columns=["peak", "r", "prior_mass", "simulator", "accuracy", "mean_p_true", "nll", "brier", "ece10",
                  "prior_on_wrong", "posterior_on_wrong", "predicted_wrong_peak", "lost_vs_uniform", "gained_vs_uniform",
                  "accuracy_weak", "accuracy_strong"])
mean = d.groupby(["peak", "x"]).mean(numeric_only=True)
X = sorted(d.x.unique())
TICKS = ["14", "20", "25", "40", "60"]
XL = (np.log(0.82), np.log(11.0))
PEAK = [("true", "Peaked on true diagnosis", C["ours"], "o"), ("wrong", "Peaked on a wrong diagnosis", C["out"], "s")]


def lines(ax, metric, thin=True, ls="-", label=True, mk_size=3.2):
    clean(ax, "y")
    for key, lab, col, mk in PEAK:
        if thin:
            for _, q in d[d.peak == key].groupby("simulator"):
                ax.plot(q.x, q[metric], color=col, lw=0.4, alpha=0.3)
        ax.plot(X, mean.loc[key][metric], color=col, lw=1.5, ls=ls, marker=mk, ms=mk_size, markeredgecolor="white",
                markeredgewidth=0.4, label=lab if label else None, zorder=3)
    ax.set_xticks(X)
    ax.set_xticklabels(TICKS)
    ax.set_xlim(*XL)
    ax.set_xlabel("Prior on peaked class (%)")


fig = plt.figure(figsize=(W2, 56 * MM))
gs = fig.add_gridspec(1, 5, left=0.058, right=0.985, top=0.82, bottom=0.20, wspace=0.52)

ax = fig.add_subplot(gs[0, 0])
lines(ax, "accuracy")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(60, 100)
for key, col, dy in [("true", C["ours"], 2.2), ("wrong", C["out"], -4.6)]:
    v = mean.loc[key]["accuracy"].to_numpy()
    ax.text(X[-1], v[-1] + dy, f"{v[-1]:.1f}", color=C["text"], fontsize=5.8, ha="center")
ax.text(X[0] + 0.1, mean.loc["true"]["accuracy"].iloc[0] - 5.0, f"{mean.loc['true']['accuracy'].iloc[0]:.1f}",
        color=C["text"], fontsize=5.8, ha="left")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01),
           handlelength=2.0, columnspacing=2.0)
panel(ax, "a", dx=-0.32, dy=1.06)

ax = fig.add_subplot(gs[0, 1])
lines(ax, "mean_p_true")
ax.set_ylabel("Probability of true diagnosis")
ax.set_ylim(0.4, 1.0)
panel(ax, "b", dx=-0.32, dy=1.06)

ax = fig.add_subplot(gs[0, 2])
clean(ax, "y")
w = d[d.peak == "wrong"]
for _, q in w.groupby("simulator"):
    ax.plot(q.x, q.posterior_on_wrong, color=C["out"], lw=0.4, alpha=0.3)
rr = np.linspace(0.82, 11.0, 200)
ax.plot(np.log(rr), rr / (rr + K - 1), color=C["mute"], lw=0.7, ls=(0, (2, 1.5)))
ax.text(XL[0] + 0.05, 0.46, "posterior = prior", color=C["mute"], fontsize=5.8, ha="left")
ax.plot(X, mean.loc["wrong"]["posterior_on_wrong"], color=C["out"], lw=1.5, marker="s", ms=3.2,
        markeredgecolor="white", markeredgewidth=0.4, zorder=3)
ax.set_xticks(X)
ax.set_xticklabels(TICKS)
ax.set_xlim(*XL)
ax.set_ylim(0, 0.65)
ax.set_xlabel("Prior on wrong diagnosis (%)")
ax.set_ylabel("Posterior on wrong diagnosis")
panel(ax, "c", dx=-0.32, dy=1.06)

ax = fig.add_subplot(gs[0, 3])
lines(ax, "accuracy_strong", label=False)
lines(ax, "accuracy_weak", thin=False, ls=(0, (3, 1.5)), label=False)
ax.text(XL[0] + 0.05, 100.2, "near-certain (solid)", color=C["text"], fontsize=5.6, ha="left", va="bottom")
ax.text(XL[0] + 0.05, 55.0, "uncertain (dashed)", color=C["text"], fontsize=5.6, ha="left", va="center")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(50, 106)
panel(ax, "d", dx=-0.32, dy=1.06)

ax = fig.add_subplot(gs[0, 4])
clean(ax, "y")
for key, metric, col, mk in [("true", "gained_vs_uniform", C["ours"], "o"), ("wrong", "lost_vs_uniform", C["out"], "s")]:
    for _, q in d[d.peak == key].groupby("simulator"):
        ax.plot(q.x, q[metric], color=col, lw=0.4, alpha=0.3)
    ax.plot(X, mean.loc[key][metric], color=col, lw=1.5, marker=mk, ms=3.2, markeredgecolor="white",
            markeredgewidth=0.4, zorder=3)
ax.text(XL[0] + 0.05, 8.5, "corrected", color=C["text"], fontsize=5.8, ha="left")
ax.text(np.log(6.4), 18.6, "broken", color=C["text"], fontsize=5.8, ha="right")
ax.set_xticks(X)
ax.set_xticklabels(TICKS)
ax.set_xlim(*XL)
ax.set_ylim(0, 22)
ax.set_xlabel("Prior on peaked class (%)")
ax.set_ylabel("Reports changed (%)")
panel(ax, "e", dx=-0.32, dy=1.06)

# fixed canvas (180 mm): the tight bbox clips the last x-axis label with this layout
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"supp_fig3_prior.{ext}"), bbox_inches=None)
plt.close(fig)
print(mean[["accuracy", "mean_p_true", "posterior_on_wrong", "accuracy_weak", "accuracy_strong",
            "gained_vs_uniform", "lost_vs_uniform"]].round(3).to_string())
