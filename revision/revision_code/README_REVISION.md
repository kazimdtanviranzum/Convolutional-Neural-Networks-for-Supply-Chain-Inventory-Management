# Additional experiments for the revised manuscript

These scripts extend the original package (scim/ and run_all.py) and reproduce every
new table and figure of the revision. Copy the contents of `revision_code/` to the repository root,
next to `scim/` and `artifacts/`, and write outputs to `results/` (the released outputs are in
`revision_results/`).

| Script | Purpose | Manuscript |
|---|---|---|
| gen_data.py | regenerates the offline datasets (master seed 20260819) | Sec. 4.1 |
| exp1_main.py, exp1_drlbd10.py | main comparison with KPIs, new baselines, exact-cost controllers, anchors-only | Tables 10, 13, 16, 21 |
| exp2_nsel.py | pool-size selection on the validation block | Table 21 |
| exp3_rank.py, exp3b_ens.py, rankdiag.py | ranking diagnostics with exact expected costs and state-centered statistics | Tables 17, 18, 27 |
| exp4_arch.py, archs.py | architecture ablation (CNN, MLP, GRU, no history) | Table 22 |
| exp5_train.py, exp5_eval.py | seeds 43 and 44 for all configurations | Table 23 |
| exp6_factorial.py | production x shipping factorial | Table 29 |
| exp7_cotrain.py | PPO trained with the shipping MILP in the loop | Table 14 |
| dp2.c, exp8_bounds.py | exact DP optimum (two warehouses) and perfect-information bounds | Table 12 |
| exp9_stress.py | demand-misspecification stress tests | Table 28 |
| exp11_agree.py | CBC versus budget-DP agreement on the shipping MILP | Table 14 |
| exp12_rollout.py | rollout-policy sensitivity | Sec. 6.10 |
| timing.py, offline_timing.py | dedicated latency and offline-cost measurements | Tables 4, 15, 31 |
| collect.py, fig4.py, figs56.py | tables and figures | all |

Compile the DP with `gcc -O3 -march=native -o dp2 dp2.c -lm`.
`safeload.py` loads the released checkpoints with a whitelisted unpickler.

## Results

`../revision_results/` holds every CSV, JSON log and figure produced by these scripts,
including all 250 evaluation-episode costs per policy and configuration (`new_epi_*.csv`),
the unsmoothed training logs behind Figure 4 (`training_logs_s42.json`, `train_log_*.json`)
and the paired statistics with Holm adjustment (`T11_with_holm.csv`).
