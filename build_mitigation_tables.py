#!/usr/bin/env python3
"""Tables and figure for the Section 7.3 mitigation study."""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps

RES, OUT, FIG = "results", "tables", "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 160, "axes.grid": True,
                     "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False})

main = pd.read_csv(f"{RES}/main_comparison.csv")
dag = pd.read_csv(f"{RES}/mitigation_dagger.csv")
sel = pd.read_csv(f"{RES}/mitigation_round_selection.csv")
for f in glob.glob(f"{RES}/mitigation_dagger_extra_*.csv"):
    e = pd.read_csv(f)
    dag = pd.concat([dag, e[[c for c in e.columns if c in dag.columns]]],
                    ignore_index=True)
dag = dag.drop_duplicates(["setting", "round"]).sort_values(["setting", "round"])
dag.to_csv(f"{OUT}/T16_dagger_rounds.csv", index=False)

SETS = ["small_bernoulli", "small_custom", "large_5w", "large_10w",
        "long_horizon_24", "high_backorder"]
CLASSICAL = ["Static sQ (fixed)", "Tuned sQ (DE)", "Base-stock (s,S)", "DataDrivenSQ"]


def ref(setting, policy):
    g = main[(main.setting == setting) & (main.policy == policy)]
    return float(g.mean_cost.iloc[0]) if len(g) else np.nan


def best_classical(setting):
    g = main[(main.setting == setting) & (main.policy.isin(CLASSICAL))]
    r = g.sort_values("mean_cost").iloc[0]
    return r.policy, float(r.mean_cost)


def best_offline_cnnmpc(setting):
    g = main[(main.setting == setting) & (main.policy.str.contains("CNN-MPC"))]
    r = g.sort_values("mean_cost").iloc[0]
    return r.policy, float(r.mean_cost), float(r.ms_per_decision)


# --------------------------------------------------------------- headline #
rows = []
for s in SETS:
    chosen = sel[(sel.setting == s) & (sel.selected == True)]
    if not len(chosen):
        continue
    c = chosen.iloc[0]
    bc_name, bc = best_classical(s)
    off_name, off, off_ms = best_offline_cnnmpc(s)
    dr = ref(s, "DRLBD")
    rows.append(dict(
        setting=s,
        offline_CNNMPC=round(off, 1),
        onpolicy_CNNMPC=round(float(c.eval_cost), 1),
        onpolicy_round=int(c["round"]),
        onpolicy_ci=f"[{c.eval_ci_lo:.1f}, {c.eval_ci_hi:.1f}]",
        improvement_pct=round(100 * (float(c.eval_cost) / off - 1), 2),
        DRLBD=round(dr, 1),
        vs_DRLBD_before_pct=round(100 * (off / dr - 1), 1),
        vs_DRLBD_after_pct=round(100 * (float(c.eval_cost) / dr - 1), 1),
        best_classical=bc_name,
        best_classical_cost=round(bc, 1),
        vs_bestclassical_before_pct=round(100 * (off / bc - 1), 1),
        vs_bestclassical_after_pct=round(100 * (float(c.eval_cost) / bc - 1), 1),
        ms_per_decision=round(float(c.ms_per_decision), 2),
        DRLBD_ms_per_decision=round(float(
            main[(main.setting == s) & (main.policy == "DRLBD")]
            .ms_per_decision.iloc[0]), 2)))
head = pd.DataFrame(rows)
head["speedup_vs_DRLBD"] = (head.DRLBD_ms_per_decision /
                            head.ms_per_decision).round(2)
head.to_csv(f"{OUT}/T17_mitigation_headline.csv", index=False)

# ------------------------------------------------------------ paired stats #
epi_main = pd.read_csv(f"{RES}/episode_level_costs.csv")
epi_sel = pd.read_csv(f"{RES}/mitigation_selected_episodes.csv")
pr = []
rng = np.random.default_rng(11)
for s in SETS:
    a = epi_sel[epi_sel.setting == s].sort_values("episode").cost.to_numpy()
    if not len(a):
        continue
    piv = epi_main[epi_main.setting == s].pivot(index="episode",
                                                columns="policy", values="cost")
    for other in list(piv.columns):
        b = piv[other].to_numpy()
        n = min(len(a), len(b))
        d = a[:n] - b[:n]
        boot = d[rng.integers(0, n, (10000, n))].mean(1)
        pr.append(dict(setting=s, baseline=other,
                       mean_paired_diff=round(float(d.mean()), 2),
                       pct=round(100 * float(d.mean()) / b[:n].mean(), 2),
                       pct_ci=f"[{100*np.percentile(boot,2.5)/b[:n].mean():.1f}, "
                              f"{100*np.percentile(boot,97.5)/b[:n].mean():.1f}]",
                       p_wilcoxon=float(sps.wilcoxon(a[:n], b[:n]).pvalue),
                       win_rate=round(float((d < 0).mean()), 3)))
pd.DataFrame(pr).to_csv(f"{OUT}/T18_mitigation_paired.csv", index=False)

for src, dst in [("mitigation_kappa_sweep.csv", "T19_kappa_sweep.csv"),
                 ("mitigation_ensemble.csv", "T20_ensemble_variants.csv"),
                 ("mitigation_ranking.csv", "T21_mitigation_ranking.csv"),
                 ("mitigation_combo.csv", "T22_combined_variant.csv"),
                 ("mitigation_round_selection.csv", "T23_round_selection.csv")]:
    if os.path.exists(f"{RES}/{src}"):
        pd.read_csv(f"{RES}/{src}").to_csv(f"{OUT}/{dst}", index=False)

# ------------------------------------------------------------------ figure #
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))

for s in SETS:
    g = dag[dag.setting == s]
    if not len(g):
        continue
    base = float(g[g["round"] == 0].mean_cost.iloc[0])
    ax[0].plot(g["round"], 100 * (g.mean_cost / base - 1), "o-", ms=4, label=s)
ax[0].axhline(0, color="#444", lw=1)
ax[0].set_xlabel("on-policy round")
ax[0].set_ylabel("cost relative to round 0 (%)")
ax[0].set_title("On-policy retraining", fontsize=9.5, fontweight="bold")
ax[0].legend(fontsize=6.5, frameon=False)

y = np.arange(len(head))
ax[1].barh(y - .2, head.vs_DRLBD_before_pct, .38, color="#c98b8b",
           label="offline surrogate")
ax[1].barh(y + .2, head.vs_DRLBD_after_pct, .38, color="#1f6f9b",
           label="+ on-policy retraining")
ax[1].axvline(0, color="#444", lw=1)
ax[1].set_yticks(y); ax[1].set_yticklabels(head.setting, fontsize=7.5)
ax[1].invert_yaxis()
ax[1].set_xlabel("cost relative to DRLBD (%)")
ax[1].set_title("Gap to online MILP", fontsize=9.5, fontweight="bold")
ax[1].legend(fontsize=7.5, frameon=False)

rk = pd.read_csv(f"{RES}/mitigation_ranking.csv")
rk["family"] = rk.variant.str.replace(r" \(k=.*\)", "", regex=True) \
                        .str.replace(r" round \d+", "", regex=True)
ORDER = ["single (baseline)", "conservative ensemble", "DAgger"]
COLS = {"single (baseline)": "#c98b8b", "conservative ensemble": "#e0a13c",
        "DAgger": "#1f6f9b"}
sets2 = sorted(rk.setting.unique())
w = .26
for i, fam in enumerate(ORDER):
    g = rk[rk.family == fam].groupby("setting").regret_pct.mean().reindex(sets2)
    ax[2].bar(np.arange(len(sets2)) + (i - 1) * w, g.values, w,
              color=COLS[fam],
              label="offline surrogate" if fam == "single (baseline)"
              else ("conservative ensemble" if "ensemble" in fam
                    else "on-policy retraining"))
ax[2].set_xticks(np.arange(len(sets2)))
ax[2].set_xticklabels(sets2, fontsize=7.5)
ax[2].set_ylabel("regret on the controller's own states (%)")
ax[2].set_title("Ranking quality under distribution shift",
                fontsize=9.5, fontweight="bold")
ax[2].legend(fontsize=7, frameon=False)

fig.tight_layout()
fig.savefig(f"{FIG}/F16_mitigations.png", bbox_inches="tight")
plt.close(fig)

print(head.to_string(index=False))
print("\nwrote T16-T23 and figures/F16_mitigations.png")
