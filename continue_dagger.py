#!/usr/bin/env python3
"""Continue DAgger from the saved dataset/checkpoints for additional rounds."""
import json, pickle, sys, time
import pandas as pd, numpy as np
import run_all as R
from scim.evaluate import run_episodes
from scim.mitigations import collect_on_policy
from scim.models import train_surrogate
from run_mitigations import load_bits, make_controller, TUNE_SEED_BASE

ART, RES = "artifacts", "results"
mcfg = json.load(open(f"{ART}/mpc_config.json"))
name = sys.argv[1]; start = int(sys.argv[2]); end = int(sys.argv[3]); N = 200
p, _, ppo, ones, ctgs, dm = load_bits(name)
cfg = mcfg[name]
df = pd.read_parquet(f"{ART}/dagger_dataset_{name}.parquet")
one, ctg = pickle.load(open(f"{ART}/dagger_{name}_r{start}.pkl", "rb"))
rows = []
for rd in range(start + 1, end + 1):
    t0 = time.perf_counter()
    coll = make_controller(name, one, ctg, ppo, p, dm, cfg, N, 1234 + rd, "collector")
    new = collect_on_policy(p, coll, 1000, n_counterfactual=4, epsilon=0.15,
                            seed=7_000_000 + 100_000 * rd,
                            episode_id_offset=10_000_000 * rd,
                            K=R.CTG_K, gamma=R.CTG_GAMMA)
    df = pd.concat([df, new], ignore_index=True)
    print(f"  round {rd}: +{len(new):,} rows ({time.perf_counter()-t0:.0f}s), total {len(df):,}", flush=True)
    one = train_surrogate(df, p, target="cost", seed=42, verbose=False)
    ctg = train_surrogate(df, p, target=f"cost_to_go_K{R.CTG_K}", seed=42, verbose=False)
    pickle.dump((one, ctg), open(f"{ART}/dagger_{name}_r{rd}.pkl", "wb"))
    df.to_parquet(f"{ART}/dagger_dataset_{name}.parquet")
    pol = make_controller(name, one, ctg, ppo, p, dm, cfg, N, R.MASTER_SEED, f"r{rd}")
    v = run_episodes(pol, p, n_episodes=60, seed_base=TUNE_SEED_BASE)
    e = run_episodes(pol, p, n_episodes=250)
    rows.append(dict(setting=name, round=rd, n_rows=len(df),
                     val_r2=one.history["best_val_r2"], val_cost=v["mean_cost"],
                     mean_cost=e["mean_cost"], ci_lo=e["ci_lo"], ci_hi=e["ci_hi"],
                     ms_per_decision=e["ms_per_decision"]))
    print(f"  round {rd}: val={v['mean_cost']:.1f}  eval={e['mean_cost']:.1f} "
          f"[{e['ci_lo']:.1f}, {e['ci_hi']:.1f}]", flush=True)
pd.DataFrame(rows).to_csv(f"{RES}/mitigation_dagger_extra_{name}.csv", index=False)
