import sys, time, pickle, numpy as np, pandas as pd
from common import *
from archs import train
from rankdiag import diag
name = sys.argv[1]; kinds = sys.argv[2].split(",")
p = P(name); df = df_of(name); dm = EmpiricalDemandModel(df, p); ppo = ppo_of(name); s1, s2 = cnn_of(name)
stage = StageCost(p, lambda t: true_pmf(p, t))
rand_states = evaluate(RandomFeasible(seed=3), p, n_episodes=40, warmup=0, collect_states=True)["states"]
rng = np.random.default_rng(5); rand_states = [rand_states[i] for i in rng.choice(len(rand_states), 150, False)]
rows = []
for kind in kinds:
    t0 = time.time()
    sur = s1 if kind == "cnn_orig" else train(df, p, kind)
    tt = time.time() - t0
    pol = make_cnn_controller(name, sur, s2, ppo, p, dm, 200, MASTER_SEED, f"{kind}")
    r = evaluate(pol, p)
    f, r2r, r2c = diag(sur, ppo, p, rand_states, stage, kind, np.random.default_rng(11), p["J"] <= 2)
    rows.append(dict(setting=name, arch=kind, val_r2=sur.history["best_val_r2"], epochs=sur.history.get("epochs_run"), n_params=sur.history.get("n_params"),
                     train_s=tt, mean_cost=r["mean_cost"], ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], spearman=f.spearman.mean(), regret_pct=f.regret_pct.mean(), r2_centered=r2c))
    pd.DataFrame([dict(setting=name, arch=kind, episode=e, cost=c) for e, c in enumerate(r["costs"])]).to_csv(f"results/arch_epi_{name}_{kind}.csv", index=False)
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"results/arch_{name}_{sys.argv[2].replace(',', '_')}.csv", index=False)
