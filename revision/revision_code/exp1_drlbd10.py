import time, numpy as np, pandas as pd
from common import *
name = "large_10w"; p = P(name); ppo = ppo_of(name)
pol = DRLBD(ppo, p, n_scenarios=10, time_limit=2.0, seed=MASTER_SEED)
r = evaluate(pol, p); st = pol.stats
extra = dict(milp_build=np.mean(st["build_ms"]), milp_solve=np.mean(st["solve_ms"]), milp_p95=np.percentile(st["solve_ms"], 95), pct_opt=np.mean([s == "Optimal" for s in st["status"]]) * 100,
             n_timelimit=int(np.sum([s != "Optimal" for s in st["status"]])), solve_max=np.max(st["solve_ms"]))
pd.DataFrame([row_of(r, extra)]).to_csv("results/new_main_large_10w_drlbd.csv", index=False)
pd.DataFrame([dict(setting=name, policy="DRLBD", episode=e, cost=c) for e, c in enumerate(r["costs"])]).to_csv("results/new_epi_large_10w_drlbd.csv", index=False)
np.save("results/drlbd10_solve_ms.npy", np.array(st["solve_ms"]))
print(r["mean_cost"], extra, flush=True)
