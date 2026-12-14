"""Dedicated latency benchmark: run alone, single-threaded, 50 timed episodes."""
import sys, time, numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from common import *

class DRLBDHighs(DRLBD):
    name = "DRLBD (HiGHS in-process)"
    def act(self, obs, env):
        t0 = time.perf_counter(); x = self.ppo.production(obs); p = self.params
        J = env.J; A = env.availability(x); h = env.headroom(); dem = self._scenarios(env); S = len(dem)
        n = 2 * J + 2 * S * J
        c = np.zeros(n); c[:J] = p["var_logistic_cost"]; c[J:2*J] = p["fixed_logistic_cost"]
        c[2*J:] = np.concatenate([np.full(S*J, p["wh_storage_cost"] / S), np.full(S*J, p["backorder_cost"] / S)])
        lb = np.zeros(n); ub = np.full(n, np.inf); ub[:J] = h
        integ = np.zeros(n); integ[:2*J] = 1
        Am = lil_matrix((1 + J + 2 * S * J, n)); lo = []; hi = []; r = 0
        Am[r, :J] = 1; lo.append(-np.inf); hi.append(A); r += 1
        for j in range(J):
            Am[r, J + j] = p["vehicle_cap"]; Am[r, j] = -1; lo.append(0); hi.append(np.inf); r += 1
        for s in range(S):
            for j in range(J):
                st = 2*J + s*J + j; bo = 2*J + S*J + s*J + j; inv0 = env.wh_stocks[j] - dem[s, j]
                Am[r, st] = 1; Am[r, j] = -1; lo.append(inv0); hi.append(np.inf); r += 1
                Am[r, bo] = 1; Am[r, j] = 1; lo.append(-inv0); hi.append(np.inf); r += 1
        res = milp(c, constraints=LinearConstraint(Am.tocsr(), lo, hi), integrality=integ, bounds=Bounds(lb, ub), options=dict(time_limit=2.0, mip_rel_gap=1e-4))
        z = np.round(res.x[:J]).astype(np.int64) if res.x is not None else np.zeros(J, dtype=np.int64)
        self.stats["solve_ms"].append((time.perf_counter() - t0) * 1e3)
        return x, env.project_feasible(x, z)

name = sys.argv[1]; NE = 50
p = P(name); tp = tuned(name); df = df_of(name); dm = EmpiricalDemandModel(df, p); ppo = ppo_of(name); s1, s2 = cnn_of(name)
cfg = MCFG[name]; H = int(cfg["horizon"]); st_fit = StageCost(p, lambda t: fitted_pmf(dm, t))
sel = pd.read_csv("results/mitigation_round_selection.csv"); rd = int(sel[(sel.setting == name) & (sel.selected == True)]["round"].iloc[0])
d1, d2 = (s1, s2) if rd == 0 else dagger_of(name, rd)
nsel = int(pd.read_csv(f"results/nsel_{name}.csv")["N_selected"].iloc[0])
pols = [BaseStock(*tp["bs"], name="Base-stock (s,S)"), ppo,
        DRLBD(ppo, p, n_scenarios=10, time_limit=2.0, seed=MASTER_SEED),
        DRLBDHighs(ppo, p, n_scenarios=10, time_limit=2.0, seed=MASTER_SEED),
        ExactShip(ppo_prod(ppo), p, mode="saa", S=10, seed=MASTER_SEED, include_factory_holding=False, name="DP replica of MILP"),
        ExactShip(ppo_prod(ppo), p, stage=st_fit, name="Exact one-step DP (fitted)"),
        CNNSSC(s1, ppo, p, n_candidates=200, seed=MASTER_SEED, proposal="uniform", name="CNN one-step (N=200)")]
for N in sorted({25, 200, 500, nsel}):
    pols.append(make_cnn_controller(name, s1, s2, ppo, p, dm, N, MASTER_SEED, f"CNN-MPC H={H} (N={N})"))
pols += [DirectCostMPC(s2, ppo, p, dm, st_fit, cost="saa", n_candidates=200, horizon=H, n_scenarios=MPC_S, gamma=GAMMA, seed=MASTER_SEED, proposal=cfg["proposal"], name=f"SAA-MPC H={H} (N=200)"),
         DirectCostMPC(s2, ppo, p, dm, st_fit, cost="expected", n_candidates=200, horizon=H, n_scenarios=MPC_S, gamma=GAMMA, seed=MASTER_SEED, proposal=cfg["proposal"], name=f"EC-MPC H={H} (N=200)"),
         make_cnn_controller(name, d1, d2, ppo, p, dm, 200, MASTER_SEED, f"CNN-MPC retrained r{rd} (N=200)")]
rows = []
for pol in pols:
    r = evaluate(pol, p, n_episodes=NE)
    extra = {}
    if isinstance(pol, DRLBD):
        stt = pol.stats
        extra = dict(solve_mean=np.mean(stt["solve_ms"]), solve_p95=np.percentile(stt["solve_ms"], 95), solve_max=np.max(stt["solve_ms"]))
        if "build_ms" in stt and len(stt["build_ms"]): extra["build_mean"] = np.mean(stt["build_ms"])
        if "status" in stt and len(stt["status"]): extra["pct_opt"] = 100 * np.mean([s == "Optimal" for s in stt["status"]])
    rows.append(dict(setting=name, policy=r["policy"], ms_per_decision=r["ms_per_decision"], ms_p95=r["ms_p95"], ms_per_episode=r["ms_per_episode"], **extra))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"results/timing_{name}.csv", index=False)
