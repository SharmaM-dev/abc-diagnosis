"""Supplementary Fig. 3: M-SMC with informative and misspecified priors on MultiCare (669 case reports, six simulators).
The prior places weight r on one diagnosis and 1 on each of the other six (r = 1.5, 2, 4, 9; prior mass 0.20-0.60 on the
favoured diagnosis). The favoured diagnosis is the true diagnosis, a wrong diagnosis drawn at random for each report, or the
look-alike: the wrong diagnosis whose ten nearest simulations lie closest to the case (per report and simulator).
Posterior = importance-weighted final M-SMC population. Thin lines are individual simulators."""
import os
import numpy as np
import pandas as pd
from nmi_style import *

PRI = os.path.join(ROOT, "experiments", "prior_misspecification")
per = pd.read_csv(os.path.join(PRI, "summary_per_simulator.csv"))
K = 7


def parse(s):
    if s == "uniform":
        return "uniform", 1.0
    peak, r = s.split("_r")
    return peak, float(r)


per[["peak", "r"]] = per.setting.apply(lambda s: pd.Series(parse(s)))
per["prior_mass"] = per.r / (per.r + K - 1)
per["x"] = np.log(per.r)
uni = per[per.peak == "uniform"]
PEAKS = ("true", "wrong", "near")
# under the uniform prior, the posterior on the look-alike (not on the random wrong diagnosis) is the reference for "near"
look0 = {}
for m in uni.simulator:
    u = pd.read_csv(os.path.join(PRI, "results", f"msmc_uniform_{m}.csv")).sort_values("observed_row")
    w = pd.read_csv(os.path.join(PRI, f"nearest_wrong_{m}.csv")).sort_values("observed_row").nearest_wrong.to_numpy()
    look0[m] = u[[f"p{k}" for k in range(K)]].to_numpy()[np.arange(len(w)), w].mean()
uni_near = uni.assign(peak="near")
uni_near["posterior_on_wrong"] = uni_near.simulator.map(look0)
d = pd.concat([uni.assign(peak="true"), uni.assign(peak="wrong"), uni_near] + [per[per.peak != "uniform"]]).sort_values(["peak", "simulator", "x"])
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
LOOK = "#B2182B"
STY = {"true": ("Prior on true diagnosis", C["ours"], "o"),
       "wrong": ("Prior on random wrong diagnosis", C["oracle"], "s"),
       "near": ("Prior on look-alike diagnosis", LOOK, "^")}


def axis(ax, xlabel="Prior on favoured class (%)"):
    ax.set_xticks(X)
    ax.set_xticklabels(TICKS)
    ax.set_xlim(*XL)
    ax.set_xlabel(xlabel)


def lines(ax, metric, peaks=PEAKS, thin=True, ls="-", label=True):
    for key in peaks:
        lab, col, mk = STY[key]
        if thin:
            for _, q in d[d.peak == key].groupby("simulator"):
                ax.plot(q.x, q[metric], color=col, lw=0.4, alpha=0.3)
        ax.plot(X, mean.loc[key][metric], color=col, lw=1.5, ls=ls, marker=mk, ms=3.4, markeredgecolor="white",
                markeredgewidth=0.4, label=lab if label else None, zorder=3)


fig = plt.figure(figsize=(W2, 58 * MM))
gs = fig.add_gridspec(1, 5, left=0.058, right=0.985, top=0.80, bottom=0.19, wspace=0.52)

ax = fig.add_subplot(gs[0, 0])
clean(ax, "y")
lines(ax, "accuracy")
axis(ax)
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(20, 102)
for key, dy in [("true", 3.5), ("wrong", 3.5), ("near", -9.0)]:
    v = mean.loc[key]["accuracy"].to_numpy()
    ax.text(X[-1], v[-1] + dy, f"{v[-1]:.1f}", color=C["text"], fontsize=5.8, ha="center")
ax.text(X[0] + 0.05, mean.loc["true"]["accuracy"].iloc[0] - 11.0, f"{mean.loc['true']['accuracy'].iloc[0]:.1f}",
        color=C["text"], fontsize=5.8, ha="left")
fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01),
           handlelength=2.0, columnspacing=2.0)
panel(ax, "a", dx=-0.32, dy=1.06)

ax = fig.add_subplot(gs[0, 1])
clean(ax, "y")
lines(ax, "mean_p_true")
axis(ax)
ax.set_ylabel("Probability of true diagnosis")
ax.set_ylim(0.2, 1.0)
panel(ax, "b", dx=-0.32, dy=1.06)

ax = fig.add_subplot(gs[0, 2])
clean(ax, "y")
rr = np.linspace(0.82, 11.0, 200)
ax.plot(np.log(rr), rr / (rr + K - 1), color=C["mute"], lw=0.7, ls=(0, (2, 1.5)))
ax.text(np.log(5.0), 0.30, "posterior\n= prior", color=C["mute"], fontsize=5.8, ha="left", va="top")
lines(ax, "posterior_on_wrong", peaks=("wrong", "near"), label=False)
axis(ax, "Prior on wrong diagnosis (%)")
ax.set_ylim(0, 0.68)
ax.set_ylabel("Posterior on wrong diagnosis")
panel(ax, "c", dx=-0.32, dy=1.06)

ax = fig.add_subplot(gs[0, 3])
clean(ax, "y")
lines(ax, "accuracy_strong", label=False)
lines(ax, "accuracy_weak", thin=False, ls=(0, (3, 1.5)), label=False)
axis(ax)
ax.text(XL[0] + 0.05, 101.5, "near-certain (solid)", color=C["text"], fontsize=5.6, ha="left", va="bottom")
ax.text(XL[0] + 0.05, 2.0, "uncertain (dashed)", color=C["text"], fontsize=5.6, ha="left", va="bottom")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 108)
panel(ax, "d", dx=-0.32, dy=1.06)

ax = fig.add_subplot(gs[0, 4])
clean(ax, "y")
for key, metric in [("true", "gained_vs_uniform"), ("wrong", "lost_vs_uniform"), ("near", "lost_vs_uniform")]:
    lab, col, mk = STY[key]
    for _, q in d[d.peak == key].groupby("simulator"):
        ax.plot(q.x, q[metric], color=col, lw=0.4, alpha=0.3)
    ax.plot(X, mean.loc[key][metric], color=col, lw=1.5, marker=mk, ms=3.4, markeredgecolor="white",
            markeredgewidth=0.4, zorder=3)
ax.text(XL[0] + 0.05, 58, "corrected: true prior\nbroken: wrong priors", color=C["text"], fontsize=5.6, ha="left", va="top")
axis(ax)
ax.set_ylim(0, 60)
ax.set_ylabel("Reports changed (%)")
panel(ax, "e", dx=-0.32, dy=1.06)

# fixed canvas (180 mm): the tight bbox clips the last x-axis label with this layout
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"supp_fig3_prior.{ext}"), bbox_inches=None)
plt.close(fig)
print(mean[["accuracy", "mean_p_true", "posterior_on_wrong", "accuracy_weak", "accuracy_strong",
            "gained_vs_uniform", "lost_vs_uniform"]].round(3).to_string())
