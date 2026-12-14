"""Sensitivity of CNN-MPC to the rollout policy: default rule (trigger at D, fill
head-room) versus the tuned base-stock rule (trigger s, order up to S, tuned x*)."""
import sys, time, numpy as np, pandas as pd
import scim.policies as SP
from common import *
name = sys.argv[1]; p = P(name); tp = tuned(name); df = df_of(name); dm = EmpiricalDemandModel(df, p); ppo = ppo_of(name); s1, s2 = cnn_of(name)
s_, S_, xt_ = tp["bs"]
def bs_rollout(fs, ws, wh_cap, factory_cap, prod_max, s_trigger):
    h = np.minimum(wh_cap, np.maximum(0, wh_cap - ws))
    need = np.where(ws < s_, np.minimum(h, np.maximum(0, int(round(S_)) - ws)), 0)
    x = np.clip(need.sum(1) - fs + int(round(xt_)), 0, prod_max).astype(np.int64)
    A = np.minimum(fs + x, factory_cap); tot = need.sum(1)
    scale = np.where(tot > A, A / np.maximum(tot, 1), 1.0)[:, None]
    z = np.floor(need * scale).astype(np.int64)
    return x, np.minimum(z, h)
rows = []
orig = SP._greedy_fill_vec
for lab, fn in (("default rollout (trigger D, fill head-room)", orig), ("tuned base-stock rollout", bs_rollout)):
    SP._greedy_fill_vec = fn
    for N in (200,):
        pol = make_cnn_controller(name, s1, s2, ppo, p, dm, N, MASTER_SEED, lab)
        rec = []
        r = evaluate(pol, p)
        rows.append(dict(setting=name, rollout=lab, N=N, mean_cost=r["mean_cost"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"]))
        pd.DataFrame([dict(setting=name, rollout=lab, episode=e, cost=c) for e, c in enumerate(r["costs"])]).to_csv(f"results/rollout_epi_{name}_{'bs' if fn is bs_rollout else 'def'}.csv", index=False)
        print(rows[-1], flush=True)
SP._greedy_fill_vec = orig
pd.DataFrame(rows).to_csv(f"results/rollout_{name}.csv", index=False)
