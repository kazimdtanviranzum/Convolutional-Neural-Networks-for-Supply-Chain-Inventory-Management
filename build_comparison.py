#!/usr/bin/env python3
"""Side-by-side comparison of the ORIGINAL submitted results and the REVISED
results, in one file, so the two can be read against each other."""

import pandas as pd

ORIG = pd.DataFrame([
    ("small_bernoulli", "Random",            1516.2, 438.7,   0.8),
    ("small_bernoulli", "Static sQ",          244.4,  27.9,   0.7),
    ("small_bernoulli", "DataDrivenSQ",      2541.2,  87.1,   0.9),
    ("small_bernoulli", "PPO surrogate",      711.2,  74.6,   0.8),
    ("small_bernoulli", "DRLBD",              737.8,  65.5, 178.7),
    ("small_bernoulli", "CNN-MPC (N=200)",    179.3,  25.1,  13.3),
    ("small_bernoulli", "CNN-MPC (N=500)",    166.7,  22.0,  16.7),
    ("large_5w",        "Random",            7515.6,1327.9,   1.6),
    ("large_5w",        "Static sQ",         2674.6, 710.9,   0.9),
    ("large_5w",        "DataDrivenSQ",      8846.5, 762.1,   1.2),
    ("large_5w",        "PPO surrogate",     6645.8, 762.1,   1.1),
    ("large_5w",        "DRLBD",             5878.0, 775.4, 354.3),
    ("large_5w",        "CNN-MPC (N=200)",   3066.0, 679.8,  23.9),
    ("large_5w",        "CNN-MPC (N=500)",   3074.4, 709.3,  32.2),
], columns=["setting", "policy_original", "mean_cost_orig", "std_orig", "ms_per_ep_orig"])

MAP = {
    "Random": "Random",
    "Static sQ": "Static sQ (fixed)",
    "DataDrivenSQ": "DataDrivenSQ",
    "PPO surrogate": "Seasonal heuristic",
    "DRLBD": "DRLBD",
    "CNN-MPC (N=200)": None,      # resolved below to the revised best-N=200 controller
    "CNN-MPC (N=500)": None,
}

NOTES = {
    "Random": "Now draws exactly uniformly from the feasible set instead of proposing "
              "infeasible vectors that the simulator rescaled.",
    "Static sQ": "Same untuned rule (s = D, Q = floor(X_max/2)). The original Section 3.2 "
                 "claim that it was Bayesian-optimised was incorrect; a genuinely tuned "
                 "(s,Q) and a base-stock policy are now reported separately.",
    "DataDrivenSQ": "Original variant used a mis-specified quantity rule. Corrected "
                    "calibration reverses the reported 'informative negative outcome'.",
    "PPO surrogate": "Renamed Seasonal heuristic - it contained no learned component. "
                     "A genuinely trained PPO agent is now reported separately.",
    "DRLBD": "Original used a seasonal heuristic for production (silent stable-baselines3 "
             "import fallback) and an LP relaxation missing the aggregate availability "
             "constraint. Now a trained PPO agent + two-stage MILP with integer vehicles.",
    "CNN-MPC (N=200)": "Now a genuine receding-horizon controller (H selected on a "
                       "validation block), exact feasible sampling, canonical candidates, "
                       "counterfactual-augmented training data.",
    "CNN-MPC (N=500)": "Same as above.",
}

new = pd.read_csv("results/main_comparison.csv")
rows = []
for _, r in ORIG.iterrows():
    g = new[new.setting == r.setting]
    pol = MAP[r.policy_original]
    if pol is None:
        tag = "N=200" if "200" in r.policy_original else "N=500"
        cand = g[g.policy.str.startswith("CNN-MPC") & g.policy.str.contains(tag)]
        pol = cand.policy.iloc[0] if len(cand) else None
    m = g[g.policy == pol]
    rows.append(dict(
        setting=r.setting,
        policy_original=r.policy_original,
        mean_cost_original=r.mean_cost_orig,
        ms_per_episode_original=r.ms_per_ep_orig,
        policy_revised=pol,
        mean_cost_revised=round(float(m.mean_cost.iloc[0]), 1) if len(m) else None,
        ci95_revised=(f"[{m.ci_lo.iloc[0]:.1f}, {m.ci_hi.iloc[0]:.1f}]" if len(m) else None),
        ms_per_decision_revised=round(float(m.ms_per_decision.iloc[0]), 2) if len(m) else None,
        ms_per_episode_revised=round(float(m.ms_per_episode.iloc[0]), 1) if len(m) else None,
        change_pct=(round(100 * (float(m.mean_cost.iloc[0]) / r.mean_cost_orig - 1), 1)
                    if len(m) else None),
        why_it_changed=NOTES[r.policy_original]))

cmp = pd.DataFrame(rows)
cmp.to_csv("tables/T00_original_vs_revised.csv", index=False)

with open("ORIGINAL_vs_REVISED.md", "w") as f:
    f.write("# Original submission vs revised results\n\n")
    f.write("Both sets of numbers are kept so the two can be read against each other. "
            "The original numbers are reproduced verbatim from Tables 4 and 5 of the "
            "submitted manuscript. The revised numbers come from the rebuilt pipeline: "
            "aggregate feasibility enforced, a genuinely trained PPO agent shared by all "
            "learned methods, a two-stage stochastic MILP with integer vehicle variables, "
            "exact uniform sampling over the feasible integer lattice, counterfactual "
            "action augmentation, a receding-horizon controller, common random numbers "
            "across policies, and single-threaded timing.\n\n")
    f.write("## Policy-by-policy reconciliation\n\n")
    f.write(cmp.to_markdown(index=False))
    f.write("\n\n## Full revised comparison, all six configurations\n\n")
    show = new[["setting", "policy", "mean_cost", "std_cost", "ci_lo", "ci_hi",
                "vs_staticSQ_pct", "vs_DRLBD_pct", "vs_bestClassical_pct",
                "ms_per_decision", "ms_per_episode"]].round(2)
    f.write(show.to_markdown(index=False))
    import os as _os
    if _os.path.exists("tables/T17_mitigation_headline.csv"):
        f.write("\n\n## Effect of on-policy retraining (Section 6.9)\n\n")
        f.write("Round selected on the validation seed block; costs on the 250 "
                "common evaluation episodes.\n\n")
        f.write(pd.read_csv("tables/T17_mitigation_headline.csv").to_markdown(index=False))
        f.write("\n\n## On-policy rounds in full\n\n")
        f.write(pd.read_csv("tables/T16_dagger_rounds.csv").round(2).to_markdown(index=False))
    f.write("\n\n## The four configurations that did not exist in the original submission\n\n")
    f.write(new[new.setting.isin(["small_custom", "large_10w", "long_horizon_24",
                                  "high_backorder"])]
            [["setting", "policy", "mean_cost", "ci_lo", "ci_hi",
              "ms_per_decision"]].round(2).to_markdown(index=False))
    f.write("\n")

print("wrote tables/T00_original_vs_revised.csv and ORIGINAL_vs_REVISED.md")
print(cmp[["setting", "policy_original", "mean_cost_original",
           "mean_cost_revised", "change_pct"]].to_string(index=False))
