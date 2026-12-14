import sys, numpy as np, pandas as pd
from common import *
name = sys.argv[1]; p = P(name); df = df_of(name); dm = EmpiricalDemandModel(df, p); ppo = ppo_of(name); s1, s2 = cnn_of(name)
rows = []
for N in (25, 50, 100, 200, 500):
    r = evaluate(make_cnn_controller(name, s1, s2, ppo, p, dm, N, 77, f"N={N}"), p, n_episodes=60, seed_base=TUNE_BASE)
    rows.append(dict(setting=name, N=N, val_cost=r["mean_cost"])); print(rows[-1], flush=True)
d = pd.DataFrame(rows); best = int(d.loc[d.val_cost.idxmin(), "N"])
out = dict(setting=name, N_selected=best)
if best not in (25, 200, 500):
    r = evaluate(make_cnn_controller(name, s1, s2, ppo, p, dm, best, MASTER_SEED, f"N={best}"), p)
    out.update(eval_cost=r["mean_cost"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"])
    pd.DataFrame([dict(setting=name, policy=f"CNN-MPC N={best}", episode=e, cost=c) for e, c in enumerate(r["costs"])]).to_csv(f"results/nsel_epi_{name}.csv", index=False)
d.to_csv(f"results/nsel_val_{name}.csv", index=False); pd.DataFrame([out]).to_csv(f"results/nsel_{name}.csv", index=False); print(out, flush=True)
