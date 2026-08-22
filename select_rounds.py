#!/usr/bin/env python3
"""Select the DAgger round on the VALIDATION seed block, then report that
round's cost on the evaluation block.

The per-round evaluation-block numbers in results/mitigation_dagger*.csv are
diagnostic; the number reported in the manuscript is the one whose round was
chosen without ever looking at the evaluation trajectories.
"""

import glob
import json
import os
import pickle
import re

import numpy as np
import pandas as pd

import run_all as R
from scim import env as E
from scim.evaluate import EVAL_SEED_BASE, run_episodes
from scim.policies import EmpiricalDemandModel
from run_mitigations import load_bits, make_controller, TUNE_SEED_BASE

ART, RES = "artifacts", "results"
N = 200
mcfg = json.load(open(f"{ART}/mpc_config.json"))

rows, epi = [], []
settings = sorted({re.match(r"dagger_(.+)_r\d+\.pkl", os.path.basename(f)).group(1)
                   for f in glob.glob(f"{ART}/dagger_*_r*.pkl")})

for name in settings:
    p, df, ppo, ones, ctgs, dm = load_bits(name)
    cfg = mcfg[name]
    cands = {0: (ones[0], ctgs[0])}
    for f in sorted(glob.glob(f"{ART}/dagger_{name}_r*.pkl")):
        rd = int(re.search(r"_r(\d+)\.pkl", f).group(1))
        with open(f, "rb") as fh:
            cands[rd] = pickle.load(fh)

    best_rd, best_val = None, np.inf
    for rd, (one, ctg) in sorted(cands.items()):
        pol = make_controller(name, one, ctg, ppo, p, dm, cfg, N, 77,
                              f"dagger r{rd}")
        v = run_episodes(pol, p, n_episodes=60, seed_base=TUNE_SEED_BASE)
        rows.append(dict(setting=name, round=rd, val_cost=v["mean_cost"]))
        print(f"  [select] {name:16s} round {rd}  val={v['mean_cost']:9.1f}",
              flush=True)
        if v["mean_cost"] < best_val:
            best_val, best_rd = v["mean_cost"], rd

    one, ctg = cands[best_rd]
    pol = make_controller(name, one, ctg, ppo, p, dm, cfg, N, R.MASTER_SEED,
                          f"CNN-MPC + on-policy (round {best_rd})")
    r = run_episodes(pol, p, n_episodes=250)
    for e, c in enumerate(r["costs"]):
        epi.append(dict(setting=name, policy=pol.name, episode=e,
                        seed=EVAL_SEED_BASE + e, cost=float(c)))
    for row in rows:
        if row["setting"] == name:
            row["selected"] = (row["round"] == best_rd)
            if row["round"] == best_rd:
                row.update(eval_cost=r["mean_cost"], eval_ci_lo=r["ci_lo"],
                           eval_ci_hi=r["ci_hi"],
                           ms_per_decision=r["ms_per_decision"],
                           ms_per_episode=r["ms_per_episode"],
                           val_r2=one.history["best_val_r2"])
    print(f"  [select] {name}: round {best_rd} selected -> eval "
          f"{r['mean_cost']:.1f} [{r['ci_lo']:.1f}, {r['ci_hi']:.1f}]", flush=True)

sel = pd.DataFrame(rows)
sel.to_csv(f"{RES}/mitigation_round_selection.csv", index=False)
pd.DataFrame(epi).to_csv(f"{RES}/mitigation_selected_episodes.csv", index=False)
print(sel.to_string(index=False))
