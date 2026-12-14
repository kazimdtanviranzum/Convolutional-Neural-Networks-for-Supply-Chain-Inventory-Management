"""Dedicated offline-cost measurement (run alone): data generation, training of both
networks, and one on-policy retraining round (collection measured on 200 episodes and
scaled to 1,000; training time scaled linearly in the number of rows)."""
import time, numpy as np, pandas as pd
from common import *
from scim.datagen import generate_dataset, add_cost_to_go
from scim.models import train_surrogate
from scim.mitigations import collect_on_policy
NCF = {"small_bernoulli": 4, "small_custom": 4, "large_5w": 4, "large_10w": 4, "long_horizon_24": 2, "high_backorder": 2}
rows = []
for s in SETTINGS:
    p = P(s); t0 = time.perf_counter()
    df = add_cost_to_go(generate_dataset(p, n_episodes=5000, master_seed=20260819, n_counterfactual=NCF[s]), K=3, gamma=0.9)
    tg = time.perf_counter() - t0
    t0 = time.perf_counter(); s1 = train_surrogate(df, p, target="cost", seed=42, verbose=False); t1 = time.perf_counter() - t0
    t0 = time.perf_counter(); s2 = train_surrogate(df, p, target="cost_to_go_K3", seed=42, verbose=False); t2 = time.perf_counter() - t0
    dm = EmpiricalDemandModel(df, p); ppo = ppo_of(s)
    ctrl = make_cnn_controller(s, s1, s2, ppo, p, dm, 200, 1235, "collector")
    t0 = time.perf_counter(); new = collect_on_policy(p, ctrl, 200, n_counterfactual=4, epsilon=0.15, seed=7_100_000, episode_id_offset=10_000_000); tc = (time.perf_counter() - t0) * 5
    grow = (len(df) + 5 * len(new)) / len(df)
    rows.append(dict(setting=s, datagen_s=tg, train_onestep_s=t1, train_ctg_s=t2, round_s=tc + (t1 + t2) * grow, rows=len(df)))
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/offline_timing.csv", index=False)
