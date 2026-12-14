import sys, numpy as np, pandas as pd
from common import *
name = sys.argv[1]; p = P(name); ppo = ppo_of(name); NE = int(sys.argv[2])
class D2(DRLBD):
    def _scenarios(self, env):
        d = super()._scenarios(env); self.last = d; return d
dr = D2(ppo, p, seed=MASTER_SEED)
def obj(env, z, dem):
    diff = (env.wh_stocks + z)[None, :] - dem
    return (p["var_logistic_cost"] * z.sum() + p["fixed_logistic_cost"] * np.ceil(z / p["vehicle_cap"]).sum()
            + (p["wh_storage_cost"] * np.maximum(diff, 0) + p["backorder_cost"] * np.maximum(-diff, 0)).sum(1).mean())
env = SupplyChainEnv(p, seed=1); gaps = []; same = 0; n = 0; nonopt = 0
for e in range(NE):
    obs = env.reset(seed=EVAL_BASE + e); done = False
    while not done:
        x, z = dr.act(obs, env); dem = dr.last; h = env.headroom(); A = env.availability(x)
        if dr.stats["status"][-1] != "Optimal": nonopt += 1
        fcs = []
        for j in range(env.J):
            v = np.arange(0, h[j] + 1); diff = (env.wh_stocks[j] + v)[:, None] - dem[None, :, j]
            fcs.append(p["var_logistic_cost"] * v + p["fixed_logistic_cost"] * np.ceil(v / p["vehicle_cap"]) + (p["wh_storage_cost"] * np.maximum(diff, 0) + p["backorder_cost"] * np.maximum(-diff, 0)).mean(1))
        zd, _ = dp_ship(fcs, h, A)
        gaps.append(obj(env, z, dem) - obj(env, zd, dem)); same += int((z == zd).all()); n += 1
        obs, _, done, _ = env.step(x, z)
g = np.array(gaps)
out = dict(setting=name, states=n, identical_decision=same / n, max_obj_gap=g.max(), min_obj_gap=g.min(), share_equal_obj=float((np.abs(g) < 1e-6).mean()), nonoptimal=nonopt)
pd.DataFrame([out]).to_csv(f"results/agree_{name}.csv", index=False); print(out, flush=True)
