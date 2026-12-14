import sys, time, pickle, json, os
from common import *
from scim.models import train_surrogate
name = sys.argv[1]; p = P(name); log = {}
for sd in (43, 44):
    f = f"artifacts/ppo_{name}_s{sd}.pkl"
    if not os.path.exists(f):
        t0 = time.time(); a = PPOProduction(p, seed=sd); a.train(n_iters=120, seed=sd); pickle.dump(a, open(f, "wb")); log[f"ppo_s{sd}"] = time.time() - t0
    f = f"artifacts/cnn_{name}_s{sd}.pkl"
    if not os.path.exists(f):
        df = df_of(name); t0 = time.time()
        s1 = train_surrogate(df, p, target="cost", seed=sd, verbose=False); t1 = time.time() - t0
        s2 = train_surrogate(df, p, target="cost_to_go_K3", seed=sd, verbose=False)
        pickle.dump((s1, s2), open(f, "wb")); log[f"cnn_s{sd}_onestep"] = t1; log[f"cnn_s{sd}_both"] = time.time() - t0
        log[f"cnn_s{sd}_r2"] = s1.history["best_val_r2"]
    print(name, sd, log, flush=True)
json.dump(log, open(f"results/train_log_{name}.json", "w"))
