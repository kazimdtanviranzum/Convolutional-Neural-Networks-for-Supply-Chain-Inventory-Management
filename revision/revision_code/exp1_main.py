import sys, time, pickle
import numpy as np, pandas as pd
from common import *
name = sys.argv[1]; skip_milp = len(sys.argv) > 2 and sys.argv[2] == "nomilp"
p = P(name); tp = tuned(name); df = df_of(name); dm = EmpiricalDemandModel(df, p)
ppo = ppo_of(name); s1, s2 = cnn_of(name)
cfg = MCFG[name]; H = int(cfg["horizon"])
sel = pd.read_csv("results/mitigation_round_selection.csv")
rd = int(sel[(sel.setting == name) & (sel.selected == True)]["round"].iloc[0])
d1, d2 = (s1, s2) if rd == 0 else dagger_of(name, rd)
st_fit = StageCost(p, lambda t: fitted_pmf(dm, t))
st_true = StageCost(p, lambda t: true_pmf(p, t))

anchor_hits = {}
def anchor_counter(tag):
    anchor_hits[tag] = [0, 0]
    def f(env, x, z):
        A = canonical_candidates(env, x)
        anchor_hits[tag][0] += int((A == z[None]).all(1).any()); anchor_hits[tag][1] += 1
    return f

def mpc(N, label, sur=s1, ter=s2, cls=None, seed=MASTER_SEED):
    if cls is not None:
        if H <= 1:
            return AnchorsOnlySSC(sur, ppo, p, n_candidates=N, seed=seed, proposal=cfg["proposal"], name=label)
        return AnchorsOnlyMPC(sur, ter, ppo, p, dm, n_candidates=N, horizon=H, n_scenarios=MPC_S, gamma=GAMMA, seed=seed, proposal=cfg["proposal"], name=label)
    return make_cnn_controller(name, sur, ter, ppo, p, dm, N, seed, label)

pols = [
  (RandomFeasible(seed=MASTER_SEED), None), (StaticSQ(), None),
  (ParamSQ(*tp["sq"], name="Tuned sQ (DE)"), None), (BaseStock(*tp["bs"], name="Base-stock (s,S)"), None),
  (DataDrivenSQ(df, p), None), (SeasonalHeuristic(), None), (ppo, None),
]
if not skip_milp:
    pols.append((DRLBD(ppo, p, n_scenarios=10, time_limit=2.0, seed=MASTER_SEED), None))
pols += [
  (NewsvendorBaseStock(p, dm), None),
  (ExactShip(ppo_prod(ppo), p, stage=st_fit, name="Exact one-step DP (fitted)"), None),
  (ExactShip(ppo_prod(ppo), p, stage=st_true, name="Exact one-step DP (true)"), None),
  (ExactShip(ppo_prod(ppo), p, mode="saa", S=10, seed=MASTER_SEED, include_factory_holding=False, name="DP replica of MILP"), None),
  (CNNSSC(s1, ppo, p, n_candidates=200, seed=MASTER_SEED, proposal="uniform", name="CNN one-step (N=200)"), None),
  (mpc(25, f"CNN-MPC H={H} (N=25)"), "N25"),
  (mpc(200, f"CNN-MPC H={H} (N=200)"), "N200"),
  (mpc(500, f"CNN-MPC H={H} (N=500)"), "N500"),
  (mpc(200, f"Anchors-only CNN-MPC H={H}", cls=True), None),
  (DirectCostMPC(s2, ppo, p, dm, st_fit, cost="saa", n_candidates=200, horizon=H, n_scenarios=MPC_S, gamma=GAMMA, seed=MASTER_SEED, proposal=cfg["proposal"], name=f"SAA-MPC H={H} (N=200)"), None),
  (DirectCostMPC(s2, ppo, p, dm, st_fit, cost="expected", n_candidates=200, horizon=H, n_scenarios=MPC_S, gamma=GAMMA, seed=MASTER_SEED, proposal=cfg["proposal"], name=f"EC-MPC H={H} (N=200)"), None),
  (mpc(200, f"CNN-MPC retrained r{rd} (N=200)", sur=d1, ter=d2), "retrained"),
]
rows, epi = [], []
for pol, tag in pols:
    t0 = time.time()
    r = evaluate(pol, p, on_decision=anchor_counter(tag) if tag else None)
    extra = {}
    if tag:
        extra["anchor_share"] = anchor_hits[tag][0] / anchor_hits[tag][1]
    if isinstance(pol, DRLBD):
        st = pol.stats
        extra.update(milp_build=np.mean(st["build_ms"]), milp_solve=np.mean(st["solve_ms"]),
                     milp_p95=np.percentile(st["solve_ms"], 95), pct_opt=np.mean([s == "Optimal" for s in st["status"]]) * 100)
    rows.append(row_of(r, extra))
    epi += [dict(setting=name, policy=r["policy"], episode=e, cost=c) for e, c in enumerate(r["costs"])]
    print(f"{name:16s} {r['policy']:34s} {r['mean_cost']:9.1f} {r['ms_per_decision']:8.2f}ms fill={r['fill_rate']:.3f} {extra.get('anchor_share','')} ({time.time()-t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(f"results/new_main_{name}.csv", index=False)
    pd.DataFrame(epi).to_csv(f"results/new_epi_{name}.csv", index=False)
