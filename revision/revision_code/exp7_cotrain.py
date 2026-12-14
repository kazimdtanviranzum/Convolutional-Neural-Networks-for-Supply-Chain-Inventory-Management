"""PPO production agent trained with the MILP shipping module (exact DP replica,
identical objective) in the training loop, then evaluated with that module."""
import sys, time, pickle, numpy as np, pandas as pd
from common import *
name = sys.argv[1]; p = P(name)
class PPOWithMILP(PPOProduction):
    ship = None
    @staticmethod
    def _train_ship(env, x):
        return PPOWithMILP.ship.act_ship(env, x)
class Shipper(ExactShip):
    def act_ship(self, env, x):
        self.prod_fn = lambda o, e: x
        return self.act(None, env)[1]
PPOWithMILP.ship = Shipper(None, p, mode="saa", S=10, seed=MASTER_SEED + 5, include_factory_holding=False)
t0 = time.time()
agent = PPOWithMILP(p, seed=42); agent.train(n_iters=120, seed=42)
tt = time.time() - t0
pickle.dump(agent.pi.state_dict(), open(f"artifacts/ppo_cotrained_{name}.pt", "wb"))
pol = ExactShip(ppo_prod(agent), p, mode="saa", S=10, seed=MASTER_SEED, include_factory_holding=False, name="DRLBD (PPO co-trained with MILP)")
r = evaluate(pol, p)
ppo = ppo_of(name)
r0 = evaluate(ExactShip(ppo_prod(ppo), p, mode="saa", S=10, seed=MASTER_SEED, include_factory_holding=False, name="DP replica of MILP"), p)
pc = paired(r["costs"], r0["costs"])
pd.DataFrame([row_of(r, dict(train_s=tt, vs_greedy_trained_pct=pc["pct"], ci_lo_pct=pc["pct_lo"], ci_hi_pct=pc["pct_hi"], p=pc["p"])), row_of(r0)]).to_csv(f"results/cotrain_{name}.csv", index=False)
pd.DataFrame([dict(setting=name, policy=r["policy"], episode=e, cost=c) for e, c in enumerate(r["costs"])]).to_csv(f"results/cotrain_epi_{name}.csv", index=False)
print(name, "co-trained", r["mean_cost"], "greedy-trained replica", r0["mean_cost"], pc, "train_s", tt, flush=True)
