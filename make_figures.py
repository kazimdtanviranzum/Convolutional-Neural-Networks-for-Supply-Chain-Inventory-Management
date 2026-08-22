#!/usr/bin/env python3
"""Figures for the revised manuscript.  All plots are built from the raw
episode-level output written by run_all.py -- none are reconstructed from
summary statistics (Reviewer 1 comment 7, on Figure 8)."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES, FIG = "results", "figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 160,
                     "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})

C = {"Random": "#9aa0a6", "Static sQ (fixed)": "#d64545", "Tuned sQ (DE)": "#e08a3c",
     "Base-stock (s,S)": "#3f8f5b", "DataDrivenSQ": "#8d6e63",
     "Seasonal heuristic": "#c0a02c", "PPO production": "#7e57c2",
     "DRLBD": "#6a3d9a"}


def col(p):
    if p in C:
        return C[p]
    return "#1f6f9b" if "MPC" in p else "#2fa3a3"


def short(p):
    return (p.replace("Static sQ (fixed)", "Static (s,Q)")
             .replace("Tuned sQ (DE)", "Tuned (s,Q)")
             .replace("Base-stock (s,S)", "Base-stock")
             .replace("Seasonal heuristic", "Seasonal")
             .replace("PPO production", "PPO")
             .replace("one-step ", ""))


main = pd.read_csv(f"{RES}/main_comparison.csv")
epi = pd.read_csv(f"{RES}/episode_level_costs.csv")
SETS = [s for s in ["small_bernoulli", "small_custom", "large_5w", "large_10w",
                    "long_horizon_24", "high_backorder"] if s in set(main.setting)]


# --------------------------------------------------------------------- F5 #
def fig_bar():
    n = len(SETS)
    fig, ax = plt.subplots(1, n, figsize=(4.1 * n, 4.4))
    ax = np.atleast_1d(ax)
    for i, s in enumerate(SETS):
        d = main[main.setting == s].sort_values("mean_cost")
        y = np.arange(len(d))
        err = np.vstack([d.mean_cost - d.ci_lo, d.ci_hi - d.mean_cost])
        ax[i].barh(y, d.mean_cost, xerr=err, color=[col(p) for p in d.policy],
                   height=.72, error_kw=dict(lw=.9, capsize=2.5, ecolor="#333"))
        ax[i].set_yticks(y)
        ax[i].set_yticklabels([short(p) for p in d.policy], fontsize=7.5)
        ax[i].invert_yaxis()
        ax[i].set_title(s, fontweight="bold", fontsize=9.5)
        ax[i].set_xlabel("mean episode cost (95% CI)")
    fig.tight_layout()
    fig.savefig(f"{FIG}/F05_policy_comparison.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------- F8 #
def fig_dist():
    """Empirical distributions from the ACTUAL 250 episode costs."""
    show = ["Static sQ (fixed)", "Base-stock (s,S)", "DRLBD"]
    n = len(SETS)
    fig, ax = plt.subplots(2, n, figsize=(4.1 * n, 6.4))
    ax = np.atleast_2d(ax.reshape(2, n))
    for i, s in enumerate(SETS):
        d = epi[epi.setting == s]
        pols = show + sorted({p for p in d.policy if "CNN-MPC" in p})
        for p in pols:
            v = d[d.policy == p].cost.to_numpy()
            if not len(v):
                continue
            ax[0, i].hist(v, bins=30, histtype="step", lw=1.6,
                          color=col(p), label=short(p), density=True)
            xs = np.sort(v)
            ax[1, i].plot(xs, np.arange(1, len(xs) + 1) / len(xs),
                          color=col(p), lw=1.6, label=short(p))
        ax[0, i].set_title(f"{s} — empirical density", fontsize=9)
        ax[1, i].set_title(f"{s} — empirical CDF", fontsize=9)
        for r in (0, 1):
            ax[r, i].set_xlabel("total episode cost")
        ax[0, i].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/F08_cost_distribution_empirical.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ paired #
def fig_paired():
    n = len(SETS)
    fig, ax = plt.subplots(1, n, figsize=(4.1 * n, 4.0))
    ax = np.atleast_1d(ax)
    for i, s in enumerate(SETS):
        d = epi[epi.setting == s]
        piv = d.pivot(index="episode", columns="policy", values="cost")
        cnn = sorted([c for c in piv.columns if "CNN-MPC" in c])
        if not cnn:
            continue
        ref = "Base-stock (s,S)" if "Base-stock (s,S)" in piv else "Static sQ (fixed)"
        labels, means, los, his = [], [], [], []
        rng = np.random.default_rng(1)
        for other in ["Static sQ (fixed)", "Tuned sQ (DE)", "Base-stock (s,S)",
                      "DRLBD", "PPO production"]:
            if other not in piv:
                continue
            df_ = piv[cnn[0]] - piv[other]
            b = df_.to_numpy()[rng.integers(0, len(df_), (5000, len(df_)))].mean(1)
            labels.append(short(other))
            means.append(100 * df_.mean() / piv[other].mean())
            los.append(100 * np.percentile(b, 2.5) / piv[other].mean())
            his.append(100 * np.percentile(b, 97.5) / piv[other].mean())
        y = np.arange(len(labels))
        ax[i].errorbar(means, y, xerr=[np.array(means) - los, np.array(his) - means],
                       fmt="o", color="#1f6f9b", capsize=3, lw=1.2, ms=5)
        ax[i].axvline(0, color="#444", lw=1)
        ax[i].set_yticks(y); ax[i].set_yticklabels(labels, fontsize=8)
        ax[i].invert_yaxis()
        ax[i].set_xlabel(f"paired cost difference of {short(cnn[0])} (%)")
        ax[i].set_title(s, fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG}/F11_paired_differences.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------- sweep #
def fig_sweep():
    f = f"{RES}/sample_size_sweep.csv"
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    sets = sorted(d.setting.unique())
    fig, ax = plt.subplots(2, len(sets), figsize=(4.3 * len(sets), 6.2))
    ax = np.atleast_2d(ax.reshape(2, len(sets)))
    for i, s in enumerate(sets):
        for ctrl, c in (("SSC", "#2fa3a3"), ("MPC", "#1f6f9b")):
            g = d[(d.setting == s) & (d.controller == ctrl)].groupby("N")
            m, sd = g.mean_cost.mean(), g.mean_cost.std()
            ax[0, i].plot(m.index, m.values, "o-", color=c, label=ctrl, ms=4)
            ax[0, i].fill_between(m.index, m - sd, m + sd, color=c, alpha=.18)
            t = g.ms_per_decision.mean()
            ax[1, i].plot(t.index, t.values, "o-", color=c, label=ctrl, ms=4)
        for r in (0, 1):
            ax[r, i].set_xscale("log"); ax[r, i].set_xlabel("candidate pool size N")
        ax[0, i].set_ylabel("mean episode cost")
        ax[1, i].set_ylabel("ms per decision")
        ax[0, i].set_title(s, fontsize=9.5, fontweight="bold")
        ax[0, i].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/F12_sample_size_sweep.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- ranking #
def fig_rank():
    f = f"{RES}/ranking_diagnostics_raw.csv"
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    sets = sorted(d.setting.unique())
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    w = .36
    for k, (metric, lab) in enumerate([("spearman", "Spearman rho (pred vs true)"),
                                       ("top5pct", "top-5% hit rate"),
                                       ("regret_pct", "regret of chosen action (%)")]):
        for m, (tag, c) in enumerate([("behavioural states", "#3f8f5b"),
                                      ("CNN-MPC states", "#d64545")]):
            g = d[d.tag == tag].groupby("setting")[metric].mean().reindex(sets)
            ax[k].bar(np.arange(len(sets)) + (m - .5) * w, g.values, w,
                      color=c, label=tag)
        ax[k].set_xticks(np.arange(len(sets)))
        ax[k].set_xticklabels(sets, rotation=25, ha="right", fontsize=7.5)
        ax[k].set_title(lab, fontsize=9.5)
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/F13_ranking_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ timing #
def fig_timing():
    n = len(SETS)
    fig, ax = plt.subplots(1, n, figsize=(4.1 * n, 4.0))
    ax = np.atleast_1d(ax)
    for i, s in enumerate(SETS):
        d = main[main.setting == s]
        keep = [p for p in d.policy if p in ("DRLBD", "Base-stock (s,S)")
                or "CNN" in p]
        d = d[d.policy.isin(keep)]
        ax[i].scatter(d.ms_per_decision, d.mean_cost,
                      c=[col(p) for p in d.policy], s=55, zorder=3)
        for _, r in d.iterrows():
            ax[i].annotate(short(r.policy), (r.ms_per_decision, r.mean_cost),
                           fontsize=6.5, xytext=(4, 3), textcoords="offset points")
        ax[i].set_xscale("log")
        ax[i].set_xlabel("ms per decision (log)")
        ax[i].set_ylabel("mean episode cost")
        ax[i].set_title(f"{s} — quality vs latency", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{FIG}/F14_latency_quality.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- per-step #
def fig_perstep():
    f = f"{RES}/per_timestep_costs.csv"
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    n = len(SETS)
    fig, ax = plt.subplots(1, n, figsize=(4.1 * n, 3.8))
    ax = np.atleast_1d(ax)
    for i, s in enumerate(SETS):
        g = d[d.setting == s]
        for p in ["Static sQ (fixed)", "Base-stock (s,S)", "DRLBD"] + \
                 sorted({x for x in g.policy if "CNN-MPC" in x}):
            v = g[g.policy == p]
            if len(v):
                ax[i].plot(v.t, v.mean_cost, "o-", ms=3, lw=1.5,
                           color=col(p), label=short(p))
        ax[i].set_xlabel("period t"); ax[i].set_ylabel("mean per-step cost")
        ax[i].set_title(s, fontsize=9.5, fontweight="bold")
        ax[i].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/F09_per_timestep_cost.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- ablation #
def fig_ablation():
    f = f"{RES}/mpc_horizon_ablation.csv"
    if not os.path.exists(f):
        return
    d = pd.read_csv(f)
    sets = sorted(d.setting.unique())
    fig, ax = plt.subplots(1, len(sets), figsize=(3.3 * len(sets), 3.6))
    ax = np.atleast_1d(ax)
    for i, s in enumerate(sets):
        g = d[d.setting == s]
        for prop, c in (("uniform", "#2fa3a3"), ("guided", "#1f6f9b")):
            h = g[g.proposal == prop].sort_values("horizon")
            ax[i].plot(h.horizon, h.val_cost, "o-", color=c, label=prop, ms=4)
        ax[i].set_xticks([1, 2, 3, 4])
        ax[i].set_xlabel("MPC horizon H"); ax[i].set_ylabel("validation cost")
        ax[i].set_title(s, fontsize=9, fontweight="bold")
        ax[i].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/F15_horizon_ablation.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- training #
def fig_training():
    import pickle
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for s in SETS:
        f = f"artifacts/cnn_{s}_s42.pkl"
        if not os.path.exists(f):
            continue
        s1, s2 = pickle.load(open(f, "rb"))
        ax[0].plot(range(1, len(s1.history["val_r2"]) + 1), s1.history["val_r2"],
                   lw=1.5, label=s)
        ax[1].plot(range(1, len(s2.history["val_r2"]) + 1), s2.history["val_r2"],
                   lw=1.5, label=s)
    ax[0].set_title("one-step cost target", fontsize=9.5)
    ax[1].set_title("K-step cost-to-go target", fontsize=9.5)
    for a in ax:
        a.set_xlabel("epoch"); a.set_ylabel("validation $R^2$"); a.set_ylim(.8, 1.0)
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/F04_training_curves.png", bbox_inches="tight")
    plt.close(fig)


for f in (fig_bar, fig_dist, fig_paired, fig_sweep, fig_rank, fig_timing,
          fig_perstep, fig_ablation, fig_training):
    try:
        f()
        print("ok", f.__name__)
    except Exception as e:
        print("FAIL", f.__name__, repr(e))
