import sys, json, numpy as np, pandas as pd
from common import *
from scim.mitigations import EnsembleSurrogate
from rankdiag import diag
name = sys.argv[1]; p = P(name); df = df_of(name); dm = EmpiricalDemandModel(df, p); ppo = ppo_of(name)
k = json.load(open("artifacts/kappa_config.json"))[name]["kappa"]
ones, ctgs = zip(*[cnn_of(name, sd) for sd in (42, 43, 44)])
ens = EnsembleSurrogate(list(ones), k); ensV = EnsembleSurrogate(list(ctgs), 0.0)
stage = StageCost(p, lambda t: true_pmf(p, t))
st = evaluate(make_cnn_controller(name, ens, ensV, ppo, p, dm, 200, 9, "e"), p, n_episodes=40, warmup=0, collect_states=True)["states"]
rng = np.random.default_rng(5); st = [st[i] for i in rng.choice(len(st), min(150, len(st)), False)]
f, r2r, r2c = diag(ens, ppo, p, st, stage, f"conservative ensemble (k={k})", np.random.default_rng(11), p["J"] <= 2)
row = dict(setting=name, tag=f"conservative ensemble (kappa={k}) states", n=len(f), r2_pooled=r2r, r2_centered=r2c, **f.drop(columns=["tag", "t"]).mean().to_dict())
pd.DataFrame([row]).to_csv(f"results/rank_ens_{name}.csv", index=False); print(row, flush=True)
