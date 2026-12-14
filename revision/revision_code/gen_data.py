import sys, time, json, os
from scim import env as E
from scim.datagen import generate_dataset, add_cost_to_go
NCF = {"small_bernoulli": 4, "small_custom": 4, "large_5w": 4, "large_10w": 4, "long_horizon_24": 2, "high_backorder": 2}
times = {}
for name in sys.argv[1:]:
    t0 = time.perf_counter()
    df = generate_dataset(E.ALL_SETTINGS[name], n_episodes=5000, master_seed=20260819, n_counterfactual=NCF[name])
    df = add_cost_to_go(df, K=3, gamma=0.9)
    df.to_parquet(f"artifacts/dataset_{name}.parquet")
    times[name] = time.perf_counter() - t0
    print(name, len(df), round(times[name], 1), flush=True)
    json.dump(times, open(f"results/datagen_time_{name}.json", "w"))
