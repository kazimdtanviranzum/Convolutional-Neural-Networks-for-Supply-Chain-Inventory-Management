import sys, numpy as np, pandas as pd
from common import *
name = sys.argv[1]; p = P(name); tp = tuned(name); df = df_of(name); dm = EmpiricalDemandModel(df, p)
ppo = ppo_of(name); s1, s2 = cnn_of(name); st_fit = StageCost(p, lambda t: fitted_pmf(dm, t))
prods = {"PPO": ppo_prod(ppo), "Base-stock rule": bs_prod(*tp["bs"])}
rows, epi = [], []
for pn, pf in prods.items():
    ships = {
      "Greedy fill": Combo(pf, greedy_ship, ""),
      "Base-stock (s,S)": Combo(pf, bs_ship(tp["bs"][0], tp["bs"][1]), ""),
      "Two-stage MILP (DRLBD module)": ExactShip(pf, p, mode="saa", S=10, seed=MASTER_SEED, include_factory_holding=False),
      "Exact one-step DP": ExactShip(pf, p, stage=st_fit),
      "CNN-MPC (selected, N=200)": WithProd(make_cnn_controller(name, s1, s2, ppo_of(name), p, dm, 200, MASTER_SEED, ""), pf, ""),
    }
    for sn, pol in ships.items():
        r = evaluate(pol, p)
        rows.append(dict(setting=name, production=pn, shipping=sn, mean_cost=r["mean_cost"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], fill_rate=r["fill_rate"]))
        epi += [dict(setting=name, production=pn, shipping=sn, episode=e, cost=c) for e, c in enumerate(r["costs"])]
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"results/factorial_{name}.csv", index=False)
pd.DataFrame(epi).to_csv(f"results/factorial_epi_{name}.csv", index=False)
