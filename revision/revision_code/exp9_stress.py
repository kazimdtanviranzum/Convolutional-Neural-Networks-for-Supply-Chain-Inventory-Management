import sys, math, numpy as np, pandas as pd
from common import *
class StressEnv(SupplyChainEnv):
    kind = "nominal"
    def generate_demand(self, t, rng=None):
        if rng is not None or self.kind == "nominal":
            return super().generate_demand(t, rng)
        r = self._rng
        if self.kind == "correlated":     # one common noise draw for all warehouses
            e = self._noise(r); base = self.seasonal_base(t)
            return np.array([max(0, base + e)] * self.J, dtype=np.int64)
        if self.kind == "surge":          # amplitude +50 % from mid-horizon
            D = self.D * (1.5 if t >= self.T // 2 else 1.0)
            base = int(math.floor(D * (1 + math.sin(2 * math.pi * (t - self.phi) / self.P))))
            return np.array([max(0, base + self._noise(r)) for _ in range(self.J)], dtype=np.int64)
        if self.kind == "phase":          # seasonal timing shifted by one period
            base = self.seasonal_base(t - 1)
            return np.array([max(0, base + self._noise(r)) for _ in range(self.J)], dtype=np.int64)
name = sys.argv[1]; p = P(name); tp = tuned(name); df = df_of(name); dm = EmpiricalDemandModel(df, p); ppo = ppo_of(name); s1, s2 = cnn_of(name)
sel = pd.read_csv("results/mitigation_round_selection.csv"); rd = int(sel[(sel.setting == name) & (sel.selected == True)]["round"].iloc[0])
d1, d2 = (s1, s2) if rd == 0 else dagger_of(name, rd); st_fit = StageCost(p, lambda t: fitted_pmf(dm, t))
rows = []
for kind in ("nominal", "correlated", "surge", "phase"):
    cls = type(f"E_{kind}", (StressEnv,), dict(kind=kind))
    pols = [BaseStock(*tp["bs"], name="Base-stock (s,S)"), ppo,
            ExactShip(ppo_prod(ppo), p, mode="saa", S=10, seed=MASTER_SEED, include_factory_holding=False, name="DRLBD (MILP replica)"),
            ExactShip(ppo_prod(ppo), p, stage=st_fit, name="Exact one-step DP"),
            make_cnn_controller(name, s1, s2, ppo, p, dm, 200, MASTER_SEED, "CNN-MPC (offline)"),
            make_cnn_controller(name, d1, d2, ppo, p, dm, 200, MASTER_SEED, "CNN-MPC (retrained)")]
    for pol in pols:
        r = evaluate(pol, p, env_cls=cls)
        rows.append(dict(setting=name, scenario=kind, policy=r["policy"], mean_cost=r["mean_cost"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], fill_rate=r["fill_rate"]))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"results/stress_{name}.csv", index=False)
