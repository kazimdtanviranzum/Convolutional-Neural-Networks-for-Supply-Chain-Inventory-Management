#!/usr/bin/env python3
"""Assemble the revised manuscript's tables from the raw result files."""

import json
import os
import pickle

import numpy as np
import pandas as pd

RES = "results"
OUT = "tables"
os.makedirs(OUT, exist_ok=True)

main = pd.read_csv(f"{RES}/main_comparison.csv")
epi = pd.read_csv(f"{RES}/episode_level_costs.csv")

ORDER = ["Random", "Seasonal heuristic", "DataDrivenSQ", "Static sQ (fixed)",
         "Tuned sQ (DE)", "Base-stock (s,S)", "PPO production", "DRLBD"]


def key(p):
    if p in ORDER:
        return (ORDER.index(p), p)
    return (len(ORDER) + (1 if "MPC" in p else 0), p)


# ---------------------------------------------------------------- Table 4' #
rows = []
for s, g in main.groupby("setting", sort=False):
    g = g.reindex(sorted(g.index, key=lambda i: key(g.loc[i, "policy"])))
    best = g.mean_cost.min()
    for _, r in g.iterrows():
        rows.append(dict(
            Setting=s, Policy=r.policy,
            **{"Mean cost": f"{r.mean_cost:,.1f}",
               "SD": f"{r.std_cost:,.1f}",
               "95% CI": f"[{r.ci_lo:,.1f}, {r.ci_hi:,.1f}]",
               "vs static (s,Q) %": f"{r.vs_staticSQ_pct:+.1f}",
               "vs DRLBD %": f"{r.vs_DRLBD_pct:+.1f}",
               "vs best classical %": f"{r.vs_bestClassical_pct:+.1f}",
               "p (Wilcoxon, vs DRLBD)": ("--" if r.policy == "DRLBD"
                                          else f"{r.vs_DRLBD_p:.2g}"),
               "ms/decision": f"{r.ms_per_decision:.2f}",
               "ms/episode": f"{r.ms_per_episode:.1f}",
               "best": "*" if abs(r.mean_cost - best) < 1e-9 else ""}))
t4 = pd.DataFrame(rows)
t4.to_csv(f"{OUT}/T04_main_comparison.csv", index=False)

# ---------------------------------------------------------------- Table 5' #
tim = main[["setting", "policy", "ms_per_decision", "ms_per_decision_p95",
            "ms_per_episode", "mean_cost"]].copy()
sp = []
for s, g in tim.groupby("setting"):
    d = g[g.policy == "DRLBD"]
    ref_dec = float(d.ms_per_decision.iloc[0]) if len(d) else np.nan
    ref_ep = float(d.ms_per_episode.iloc[0]) if len(d) else np.nan
    for _, r in g.iterrows():
        sp.append(dict(setting=s, policy=r.policy,
                       ms_per_decision=round(r.ms_per_decision, 3),
                       p95_ms_per_decision=round(r.ms_per_decision_p95, 3),
                       ms_per_episode=round(r.ms_per_episode, 2),
                       speedup_vs_DRLBD_decision=round(ref_dec / r.ms_per_decision, 2),
                       speedup_vs_DRLBD_episode=round(ref_ep / r.ms_per_episode, 2),
                       mean_cost=round(r.mean_cost, 1)))
pd.DataFrame(sp).to_csv(f"{OUT}/T05_timing.csv", index=False)

# --------------------------------------------------------- surrogate table #
sur = []
for f in sorted(os.listdir("artifacts")):
    if not (f.startswith("cnn_") and f.endswith("_s42.pkl")):
        continue
    name = f[4:-8]
    s1, s2 = pickle.load(open(f"artifacts/{f}", "rb"))
    for tag, m in (("one-step cost c(t)", s1), ("3-step cost-to-go G(t)", s2)):
        h = m.history
        sur.append(dict(setting=name, target=tag,
                        val_R2=round(h["best_val_r2"], 4),
                        val_MAE=round(min(h["val_mae"]), 3),
                        epochs=h["epochs_run"], train_rows=h["n_train_rows"],
                        val_rows=h["n_val_rows"], parameters=h["n_params"]))
pd.DataFrame(sur).to_csv(f"{OUT}/T03_surrogate_accuracy.csv", index=False)

# ------------------------------------------------------------ paired stats #
pr = []
for s, g in epi.groupby("setting"):
    piv = g.pivot(index="episode", columns="policy", values="cost")
    cnn = sorted([c for c in piv.columns if "CNN-MPC" in c])
    if not cnn:
        continue
    best_cnn = min(cnn, key=lambda c: piv[c].mean())
    from scipy import stats as sps
    rng = np.random.default_rng(3)
    for other in piv.columns:
        if other == best_cnn:
            continue
        d = (piv[best_cnn] - piv[other]).to_numpy()
        b = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
        pr.append(dict(setting=s, cnn_policy=best_cnn, baseline=other,
                       mean_paired_diff=round(d.mean(), 2),
                       ci95=f"[{np.percentile(b,2.5):.1f}, {np.percentile(b,97.5):.1f}]",
                       pct=round(100 * d.mean() / piv[other].mean(), 2),
                       pct_ci=f"[{100*np.percentile(b,2.5)/piv[other].mean():.1f}, "
                              f"{100*np.percentile(b,97.5)/piv[other].mean():.1f}]",
                       p_wilcoxon=float(sps.wilcoxon(piv[best_cnn], piv[other]).pvalue),
                       win_rate=round(float((d < 0).mean()), 3)))
pd.DataFrame(pr).to_csv(f"{OUT}/T06_paired_statistics.csv", index=False)

# -------------------------------------------------------------- pass-through #
for src, dst in [("ranking_diagnostics.csv", "T07_ranking_diagnostics.csv"),
                 ("ranking_by_regime.csv", "T08_ranking_by_regime.csv"),
                 ("sample_size_sweep.csv", "T09_sample_size_sweep.csv"),
                 ("mpc_horizon_ablation.csv", "T10_horizon_ablation.csv"),
                 ("multiseed_robustness.csv", "T11_multiseed.csv"),
                 ("cost_components.csv", "T12_cost_components.csv")]:
    if os.path.exists(f"{RES}/{src}"):
        pd.read_csv(f"{RES}/{src}").to_csv(f"{OUT}/{dst}", index=False)

if os.path.exists(f"{RES}/milp_solver_report.json"):
    j = json.load(open(f"{RES}/milp_solver_report.json"))
    pd.DataFrame([dict(setting=k, **v) for k, v in j.items()]).to_csv(
        f"{OUT}/T13_milp_solver_report.csv", index=False)

if os.path.exists("artifacts/tuned_params.json"):
    t = json.load(open("artifacts/tuned_params.json"))
    rr = []
    for k, v in t.items():
        rr.append(dict(setting=k, policy="Tuned (s,Q)", **v["tuned_sq"]))
        rr.append(dict(setting=k, policy="Base-stock (s,S)", **v["base_stock"]))
    pd.DataFrame(rr).to_csv(f"{OUT}/T14_tuned_parameters.csv", index=False)

if os.path.exists("artifacts/mpc_config.json"):
    m = json.load(open("artifacts/mpc_config.json"))
    pd.DataFrame([dict(setting=k, **v) for k, v in m.items()]).to_csv(
        f"{OUT}/T15_selected_mpc_config.csv", index=False)

print("wrote", len(os.listdir(OUT)), "tables ->", OUT)
for f in sorted(os.listdir(OUT)):
    print("  ", f)
