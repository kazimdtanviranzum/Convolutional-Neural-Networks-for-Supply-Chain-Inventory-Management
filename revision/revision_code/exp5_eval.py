import sys, numpy as np, pandas as pd
from common import *
name = sys.argv[1]; p = P(name); df = df_of(name); dm = EmpiricalDemandModel(df, p); rows = []
for sd in (42, 43, 44):
    ppo = ppo_of(name, sd); s1, s2 = cnn_of(name, sd)
    for lbl, pol, cs in [("PPO production", ppo, 0), ("DRLBD (MILP replica)", ExactShip(ppo_prod(ppo), p, mode="saa", S=10, seed=MASTER_SEED, include_factory_holding=False), 0)] + \
                        [(f"CNN-MPC selected (N=200)", make_cnn_controller(name, s1, s2, ppo, p, dm, 200, cs, ""), cs) for cs in (1, 2)]:
        r = evaluate(pol, p)
        rows.append(dict(setting=name, policy=lbl, train_seed=sd, cand_seed=cs, val_r2=s1.history["best_val_r2"], mean_cost=r["mean_cost"], sem=r["std_cost"] / np.sqrt(250)))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"results/seeds_{name}.csv", index=False)
