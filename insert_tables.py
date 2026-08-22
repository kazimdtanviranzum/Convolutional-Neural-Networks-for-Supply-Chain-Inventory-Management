#!/usr/bin/env python3
"""Insert the full result tables into the manuscript parts, then renumber all
figures and tables sequentially in document order."""

import re

import pandas as pd

RED_O, RED_C = "⟦", "⟧"


def md(df, headers=None, red_body=True):
    cols = headers or list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, float):
                v = f"{v:,.4g}" if abs(v) < 1 else f"{v:,.2f}"
            v = str(v).replace("|", "/")
            cells.append(f"{RED_O}{v}{RED_C}" if red_body else v)
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def blk(caption, table_md):
    return f"\n{caption}\n\n{table_md}\n"


# ------------------------------------------------------------------ sources #
main = pd.read_csv("results/main_comparison.csv")
POL_ORDER = ["Random", "Seasonal heuristic", "DataDrivenSQ", "Static sQ (fixed)",
             "Tuned sQ (DE)", "Base-stock (s,S)", "PPO production", "DRLBD"]
SET_ORDER = ["small_bernoulli", "small_custom", "large_5w", "large_10w",
             "long_horizon_24", "high_backorder"]


def pkey(p):
    return (POL_ORDER.index(p), p) if p in POL_ORDER else (99 + ("MPC" in p), p)


main["_s"] = main.setting.map({s: i for i, s in enumerate(SET_ORDER)})
main["_p"] = main.policy.map(pkey)
main = main.sort_values(["_s", "_p"])

t_main = pd.DataFrame({
    "Configuration": main.setting,
    "Policy": main.policy,
    "Mean cost": main.mean_cost.map(lambda v: f"{v:,.1f}"),
    "SD": main.std_cost.map(lambda v: f"{v:,.1f}"),
    "95 % CI": [f"[{a:,.1f}, {b:,.1f}]" for a, b in zip(main.ci_lo, main.ci_hi)],
    "vs static (s,Q) %": main.vs_staticSQ_pct.map(lambda v: f"{v:+.1f}"),
    "vs DRLBD %": main.vs_DRLBD_pct.map(lambda v: f"{v:+.1f}"),
    "vs best classical %": main.vs_bestClassical_pct.map(lambda v: f"{v:+.1f}"),
    "ms / decision": main.ms_per_decision.map(lambda v: f"{v:.2f}"),
    "ms / episode": main.ms_per_episode.map(lambda v: f"{v:,.1f}"),
})

pair = pd.read_csv("tables/T06_paired_statistics.csv")
pair = pair[pair.baseline.isin(["Static sQ (fixed)", "Tuned sQ (DE)",
                                "Base-stock (s,S)", "DataDrivenSQ", "DRLBD",
                                "PPO production"])]
t_pair = pd.DataFrame({
    "Configuration": pair.setting, "CNN-MPC variant": pair.cnn_policy,
    "Baseline": pair.baseline,
    "Mean paired difference": pair.mean_paired_diff.map(lambda v: f"{v:+,.1f}"),
    "Difference (%)": pair.pct.map(lambda v: f"{v:+.2f}"),
    "Bootstrap 95 % CI (%)": pair.pct_ci,
    "Wilcoxon p": pair.p_wilcoxon.map(lambda v: f"{v:.2g}"),
    "Win rate": pair.win_rate.map(lambda v: f"{v:.3f}"),
})

tim = pd.read_csv("tables/T05_timing.csv")
tim["_s"] = tim.setting.map({s: i for i, s in enumerate(SET_ORDER)})
tim["_p"] = tim.policy.map(pkey)
tim = tim.sort_values(["_s", "_p"])
t_time = pd.DataFrame({
    "Configuration": tim.setting, "Policy": tim.policy,
    "ms / decision": tim.ms_per_decision.map(lambda v: f"{v:.2f}"),
    "p95 ms / decision": tim.p95_ms_per_decision.map(lambda v: f"{v:.2f}"),
    "ms / episode": tim.ms_per_episode.map(lambda v: f"{v:,.1f}"),
    "Speed-up vs DRLBD (per decision)":
        tim.speedup_vs_DRLBD_decision.map(lambda v: f"{v:,.2f}×"),
    "Mean cost": tim.mean_cost.map(lambda v: f"{v:,.1f}"),
})

milp = pd.read_csv("tables/T13_milp_solver_report.csv")
t_milp = pd.DataFrame({
    "Configuration": milp.setting, "Solver": milp.solver,
    "Scenarios": milp.scenarios, "Time limit (s)": milp.time_limit_s,
    "Relative gap tolerance": milp.gap_rel,
    "Integer variables / solve": milp.integer_vars_per_solve,
    "Model build (ms)": milp.mean_build_ms.map(lambda v: f"{v:.2f}"),
    "Mean solve (ms)": milp.mean_solve_ms.map(lambda v: f"{v:,.1f}"),
    "p95 solve (ms)": milp.p95_solve_ms.map(lambda v: f"{v:,.1f}"),
    "PPO forward (ms)": milp.mean_ppo_ms.map(lambda v: f"{v:.3f}"),
    "Solves proven optimal (%)": milp.pct_optimal.map(lambda v: f"{v:.1f}"),
})

tp = pd.read_csv("tables/T14_tuned_parameters.csv")
t_tuned = pd.DataFrame({
    "Configuration": tp.setting, "Policy": tp.policy,
    "s": tp.s.map(lambda v: f"{v:.3f}"),
    "Q": tp.Q.map(lambda v: "—" if pd.isna(v) else f"{v:.3f}"),
    "S": tp.S.map(lambda v: "—" if pd.isna(v) else f"{v:.3f}"),
    "Production target": tp.x_target.map(lambda v: f"{v:.3f}"),
    "Training cost": tp.train_cost.map(lambda v: f"{v:,.2f}"),
    "Function evaluations": tp.nfev,
})

mc = pd.read_csv("tables/T15_selected_mpc_config.csv")
t_mcfg = pd.DataFrame({
    "Configuration": mc.setting, "Proposal": mc.proposal,
    "Selected horizon H": mc.horizon,
    "Terminal value used": mc.terminal.map(lambda v: "yes" if v else "no"),
    "Validation cost": mc.val_cost.map(lambda v: f"{v:,.2f}"),
})

ab = pd.read_csv("tables/T10_horizon_ablation.csv")
ab["_s"] = ab.setting.map({s: i for i, s in enumerate(SET_ORDER)})
piv = (ab.pivot_table(index=["_s", "setting", "proposal"], columns="horizon",
                      values="val_cost").reset_index().sort_values(["_s", "proposal"]))
t_abl = pd.DataFrame({
    "Configuration": piv.setting, "Proposal": piv.proposal,
    "H = 1": piv[1].map(lambda v: f"{v:,.1f}"),
    "H = 2": piv[2].map(lambda v: f"{v:,.1f}"),
    "H = 3": piv[3].map(lambda v: f"{v:,.1f}"),
    "H = 4": piv[4].map(lambda v: f"{v:,.1f}"),
})

sw = pd.read_csv("tables/T09_sample_size_sweep.csv")
g = sw.groupby(["setting", "controller", "N"]).agg(
    mean=("mean_cost", "mean"), sd=("mean_cost", "std"),
    ms=("ms_per_decision", "mean")).reset_index()
t_sweep = pd.DataFrame({
    "Configuration": g.setting, "Controller": g.controller, "N": g.N,
    "Mean cost": g["mean"].map(lambda v: f"{v:,.1f}"),
    "SD across sampling seeds": g.sd.map(lambda v: f"{v:,.1f}"),
    "ms / decision": g.ms.map(lambda v: f"{v:.2f}"),
})

ms_ = pd.read_csv("tables/T11_multiseed.csv")
gg = ms_.groupby(["setting", "controller"]).mean_cost.agg(
    ["mean", "std", "min", "max"]).reset_index()
t_seed = pd.DataFrame({
    "Configuration": gg.setting, "Controller": gg.controller,
    "Mean": gg["mean"].map(lambda v: f"{v:,.1f}"),
    "SD across seeds": gg["std"].map(lambda v: f"{v:,.1f}"),
    "Min": gg["min"].map(lambda v: f"{v:,.1f}"),
    "Max": gg["max"].map(lambda v: f"{v:,.1f}"),
})

kp = pd.read_csv("tables/T19_kappa_sweep.csv")
kpv = kp.pivot_table(index="kappa", columns="setting", values="val_cost").reset_index()
t_kappa = pd.DataFrame({"κ": kpv.kappa.map(lambda v: f"{v:g}")})
for c in [c for c in kpv.columns if c != "kappa"]:
    t_kappa[f"{c} (validation cost)"] = kpv[c].map(lambda v: f"{v:,.1f}")

ev = pd.read_csv("tables/T20_ensemble_variants.csv")
t_ens = pd.DataFrame({
    "Configuration": ev.setting, "Scoring variant": ev.variant, "N": ev.N,
    "Mean cost": ev.mean_cost.map(lambda v: f"{v:,.1f}"),
    "95 % CI": [f"[{a:,.1f}, {b:,.1f}]" for a, b in zip(ev.ci_lo, ev.ci_hi)],
    "ms / decision": ev.ms_per_decision.map(lambda v: f"{v:.2f}"),
})

dr = pd.read_csv("tables/T16_dagger_rounds.csv")
dr["_s"] = dr.setting.map({s: i for i, s in enumerate(SET_ORDER)})
dr = dr.sort_values(["_s", "round"])
t_rounds = pd.DataFrame({
    "Configuration": dr.setting, "Round": dr["round"],
    "Training rows": dr.n_rows.map(lambda v: f"{int(v):,}"),
    "Validation R²": dr.val_r2.map(lambda v: f"{v:.4f}"),
    "Evaluation cost": dr.mean_cost.map(lambda v: f"{v:,.1f}"),
    "ms / decision": dr.ms_per_decision.map(lambda v: f"{v:.2f}"),
})

mr = pd.read_csv("tables/T21_mitigation_ranking.csv")
t_mrank = pd.DataFrame({
    "Configuration": mr.setting, "Surrogate variant": mr.variant,
    "Spearman ρ": mr.spearman.map(lambda v: f"{v:.3f}"),
    "top-1": mr.top1.map(lambda v: f"{v:.3f}"),
    "top-5 %": mr.top5pct.map(lambda v: f"{v:.3f}"),
    "Regret (%)": mr.regret_pct.map(lambda v: f"{v:.2f}"),
    "Normalised regret": mr.norm_regret.map(lambda v: f"{v:.3f}"),
    "MAE (cheapest decile)": mr.mae_low.map(lambda v: f"{v:,.2f}"),
})

# ------------------------------------------------------------- part 4 edits #
p4 = open("MANUSCRIPT_PART4.md").read()

# 5.2 -> tuned parameters table
anchor = ("⟦Classical parameters are tuned by differential evolution (SciPy, Sobol "
          "initialisation, `maxiter` = 25, `popsize` = 10, tolerance 10⁻³, no polishing) "
          "on a 60-episode training block with seed base 500,000, disjoint from the "
          "evaluation block. The optimiser used 192–832 function evaluations depending "
          "on configuration. All tuned values and their training costs are in Table 14.⟧")
p4 = p4.replace(anchor, anchor + blk(
    "**Table 14.** ⟦Tuned parameters of the classical policies, obtained by differential "
    "evolution on the training seed block (base 500,000) and evaluated on the disjoint "
    "evaluation block (base 900,000).⟧", md(t_tuned)))

# 6.2 -> full comparison replaces the summary block
old_summary_start = p4.index("**Table 4.** Full comparison")
old_summary_end = p4.index("![](figures/F05_policy_comparison.png)")
p4 = p4[:old_summary_start] + (
    "**Table 4.** Full comparison across all policies and all six configurations, each "
    "averaged over the same 250 demand trajectories under common random numbers. "
    "⟦Percentages are paired differences; confidence intervals are on the mean episode "
    "cost. The best method in each configuration is DataDrivenSQ, DRLBD, DRLBD, "
    "Base-stock, Base-stock and Base-stock respectively.⟧\n\n"
    + md(t_main, red_body=False) + "\n\n"
    + "**Table 6.** ⟦Paired comparison of the best CNN-MPC variant against every "
      "baseline over the 250 common episodes: mean paired difference, bootstrap 95 % "
      "confidence interval, Wilcoxon signed-rank p-value and episode-level win rate.⟧\n\n"
    + md(t_pair) + "\n\n") + p4[old_summary_end:]

# 6.5 -> selected config + ablation
a = ("⟦This is the empirical evidence on the sufficiency of the one-step target that "
     "Reviewer 1 requested. The honest summary is that the one-step target is sufficient "
     "in two of six configurations, insufficient in four, and that which case obtains "
     "cannot be known without testing.⟧")
p4 = p4.replace(a, a + blk(
    "**Table 15.** ⟦Horizon and proposal selected on the validation seed block, with the "
    "validation cost that motivated the choice.⟧", md(t_mcfg)) + blk(
    "**Table 10.** ⟦Full horizon and proposal ablation on the validation seed block "
    "(60 episodes, N = 500). H = 1 is the one-step CNN-SSC controller.⟧", md(t_abl)))

# 6.6 -> timing + MILP report
a = "**Table 5.** ⟦Per-decision and per-episode timing with speedups relative to DRLBD.⟧ *(Generated from `tables/T05_timing.csv`.)*"
p4 = p4.replace(a, "**Table 5.** ⟦Per-decision and per-episode timing for every policy, "
                   "measured single-threaded on one CPU core after three warm-up "
                   "episodes.⟧\n\n" + md(t_time, red_body=False) + "\n\n" + blk(
    "**Table 13.** ⟦Documentation of the two-stage stochastic MILP shipping module: "
    "solver, scenario count, time limit, gap tolerance, integer-variable count, "
    "model-construction and solve times, and achieved optimality status.⟧", md(t_milp)))

# 6.7 -> replace the duplicate caption with the full sweep table
a = "**Table 9.** ⟦Sample-size sweep for both controllers over three candidate-sampling seeds.⟧ *(Generated from `tables/T09_sample_size_sweep.csv`.)*"
p4 = p4.replace(a, "**Table 9.** ⟦Sample-size sweep in full, for both controllers, over "
                   "three candidate-sampling seeds on identical demand trajectories.⟧\n\n"
                + md(t_sweep))

# 6.8 -> already has an inline table; nothing to add beyond the seed detail table
a = ("| ⟦large_5w⟧ | ⟦CNN-MPC⟧ | ⟦2,599.2⟧ | ⟦45.0⟧ | ⟦2,560.0⟧ | ⟦2,661.1⟧ |")
p4 = p4.replace(a, a + "\n" + blk(
    "**Table 11 (detail).** ⟦Per-seed breakdown across three training seeds and two "
    "candidate-sampling seeds.⟧", md(t_seed)).rstrip())

# 6.9.1 -> kappa sweep + ensemble variants
a = ("⟦Second, large κ is catastrophic (317.5 and 351.7 at κ = 2 and 4 on the validation "
     "block), because a sufficiently pessimistic controller refuses to ship. Ensembling "
     "also triples the scoring cost, from 2.0 to 4.2 ms per decision.⟧")
p4 = p4.replace(a, a + blk(
    "**Table 19.** ⟦Pessimism coefficient κ swept on the validation seed block "
    "(60 episodes, N = 200, three-member ensemble).⟧", md(t_kappa)) + blk(
    "**Table 20.** ⟦Scoring variants on the 250 common evaluation episodes. The "
    "single-member row uses the same three-member terminal-value ensemble, so the "
    "comparison isolates the effect of ensembling the scoring network.⟧", md(t_ens)))

# 6.9.2 -> full round table after Table 17
a = ("| ⟦high_backorder⟧ | ⟦832.9⟧ | ⟦**810.6**⟧ | ⟦2⟧ | ⟦[771.9, 849.3]⟧ | ⟦−2.7 %⟧ | "
     "⟦+13.0 % → +10.0 %⟧ | ⟦+13.8 % → +10.8 %⟧ | ⟦11.55⟧ | ⟦1.2×⟧ |")
p4 = p4.replace(a, a + "\n" + blk(
    "**Table 16.** ⟦Every on-policy round, with the training-set size and validation R² "
    "at each round. Evaluation-block costs are diagnostic; the reported result uses the "
    "round selected on the validation block.⟧", md(t_rounds)).rstrip())

# 6.9.3 -> mitigation ranking
a = ("⟦Cost improvement and ranking improvement move together across variants and "
     "configurations, which is what the distribution-shift account predicts and what a "
     "pure capacity or search account would not.⟧")
p4 = p4.replace(a, a + blk(
    "**Table 21.** ⟦Ranking diagnostics recomputed on each mitigated controller's own "
    "state distribution.⟧", md(t_mrank)))

open("MANUSCRIPT_PART4.md", "w").write(p4)

# ------------------------------------------------------------- part 2 edit #
p2 = open("MANUSCRIPT_PART2.md").read()
a = ("⟦The baseline set is likewise restated, because Sections 3.2 and 7.2 of the "
     "original submission described different (s, Q) policies and only one of them "
     "generated Table 4. The revision reports the following distinct policies.⟧")
p2 = p2.replace(a, a + "\n\n**Table 2.** ⟦Baseline policies compared in the revision, "
                       "with the correction of the labels used in the original "
                       "submission.⟧")
open("MANUSCRIPT_PART2.md", "w").write(p2)
print("tables inserted")
