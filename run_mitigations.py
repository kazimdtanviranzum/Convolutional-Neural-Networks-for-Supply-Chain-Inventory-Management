#!/usr/bin/env python3
"""
Section 7.3 mitigations: does conservative ensemble scoring or on-policy
retraining close the gap left by surrogate exploitation?

Stages
  kappa  : sweep the ensemble pessimism coefficient on the VALIDATION seed block
  ens    : evaluate the selected ensemble controller on the evaluation block
  dagger : two rounds of on-policy collection + retraining, evaluated each round
  rank   : re-run the ranking / OOD diagnostics for the mitigated surrogates
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

import run_all as R
from scim import env as E
from scim.evaluate import EVAL_SEED_BASE, paired_comparison, ranking_diagnostics, run_episodes
from scim.mitigations import EnsembleSurrogate, collect_on_policy
from scim.models import train_surrogate
from scim.policies import CNNMPC, CNNSSC, EmpiricalDemandModel

ART, RES = "artifacts", "results"
TUNE_SEED_BASE = R.TUNE_SEED_BASE
KAPPAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
SEEDS = (42, 43, 44)
DAGGER_ROUNDS = 2
DAGGER_EPISODES = 1000


def _p(*a):
    print(*a, flush=True)


def load_bits(name, seeds=SEEDS):
    p = E.ALL_SETTINGS[name]
    df = R.load_df(name)
    ppo = R.get_ppo(name, seeds[0])
    ones, ctgs = [], []
    for sd in seeds:
        try:
            s1, s2 = R.get_cnn(name, sd)
        except FileNotFoundError:
            continue          # ensemble stages need all seeds; DAgger needs only one
        ones.append(s1)
        ctgs.append(s2)
    assert ones, f"no surrogate checkpoints found for {name}"
    dm = EmpiricalDemandModel(df, p)
    return p, df, ppo, ones, ctgs, dm


def make_controller(name, one, ctg, ppo, p, dm, cfg, N, seed, label):
    H = int(cfg["horizon"])
    if H <= 1:
        return CNNSSC(one, ppo, p, n_candidates=N, seed=seed,
                      proposal=cfg["proposal"], name=label)
    return CNNMPC(one, ctg, ppo, p, dm, n_candidates=N, horizon=H,
                  n_scenarios=R.MPC_S, gamma=R.CTG_GAMMA, seed=seed,
                  proposal=cfg["proposal"], name=label)


# =========================================================================== #
#  Stage: kappa sweep on the validation block                                 #
# =========================================================================== #

def stage_kappa(settings, mcfg, n_ep=60, N=200):
    rows, best = [], {}
    for name in settings:
        p, df, ppo, ones, ctgs, dm = load_bits(name)
        cfg = mcfg[name]
        bv, bk = np.inf, None
        for k in KAPPAS:
            ens1 = EnsembleSurrogate(ones, kappa=k)
            ensV = EnsembleSurrogate(ctgs, kappa=0.0)   # terminal value: mean only
            pol = make_controller(name, ens1, ensV, ppo, p, dm, cfg, N, 77,
                                  f"ens k={k}")
            r = run_episodes(pol, p, n_episodes=n_ep, seed_base=TUNE_SEED_BASE)
            rows.append(dict(setting=name, kappa=k, val_cost=r["mean_cost"],
                             ms_per_decision=r["ms_per_decision"]))
            _p(f"  [kappa] {name:16s} k={k:<4} val={r['mean_cost']:9.1f}  "
               f"{r['ms_per_decision']:6.2f} ms")
            if r["mean_cost"] < bv:
                bv, bk = r["mean_cost"], k
        best[name] = dict(kappa=bk, val_cost=round(bv, 2))
        _p(f"  [kappa] {name}: selected kappa={bk} (val {bv:.1f})")
    pd.DataFrame(rows).to_csv(f"{RES}/mitigation_kappa_sweep.csv", index=False)
    json.dump(best, open(f"{ART}/kappa_config.json", "w"), indent=2)
    return best


# =========================================================================== #
#  Stage: evaluate ensemble variants on the evaluation block                  #
# =========================================================================== #

def stage_ens(settings, mcfg, kcfg, n_ep=250):
    rows, epi = [], []
    for name in settings:
        p, df, ppo, ones, ctgs, dm = load_bits(name)
        cfg = mcfg[name]
        variants = [
            ("single (baseline)", EnsembleSurrogate(ones[:1], 0.0), 0.0),
            ("ensemble mean (K=3)", EnsembleSurrogate(ones, 0.0), 0.0),
            (f"ensemble + kappa={kcfg[name]['kappa']}",
             EnsembleSurrogate(ones, kcfg[name]["kappa"]), kcfg[name]["kappa"]),
        ]
        ensV = EnsembleSurrogate(ctgs, kappa=0.0)
        for N in (200, 500):
            for lbl, sur, k in variants:
                pol = make_controller(name, sur, ensV, ppo, p, dm, cfg, N,
                                      R.MASTER_SEED, f"{lbl} N={N}")
                r = run_episodes(pol, p, n_episodes=n_ep)
                rows.append(dict(setting=name, variant=lbl, kappa=k, N=N,
                                 mean_cost=r["mean_cost"], std_cost=r["std_cost"],
                                 ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                                 ms_per_decision=r["ms_per_decision"],
                                 ms_per_episode=r["ms_per_episode"]))
                for e, c in enumerate(r["costs"]):
                    epi.append(dict(setting=name, variant=lbl, N=N, episode=e,
                                    seed=EVAL_SEED_BASE + e, cost=float(c)))
                _p(f"  [ens] {name:16s} N={N:<4} {lbl:26s} "
                   f"{r['mean_cost']:9.1f}  {r['ms_per_decision']:6.2f} ms")
    pd.DataFrame(rows).to_csv(f"{RES}/mitigation_ensemble.csv", index=False)
    pd.DataFrame(epi).to_csv(f"{RES}/mitigation_ensemble_episodes.csv", index=False)
    return pd.DataFrame(rows)


# =========================================================================== #
#  Stage: DAgger rounds                                                       #
# =========================================================================== #

def stage_dagger(settings, mcfg, kcfg=None, rounds=DAGGER_ROUNDS,
                 n_collect=DAGGER_EPISODES, n_ep=250, N=200):
    rows, epi = [], []
    for name in settings:
        p, df0, ppo, ones, ctgs, dm = load_bits(name)
        cfg = mcfg[name]
        df = df0.copy()
        one, ctg = ones[0], ctgs[0]
        pol = make_controller(name, one, ctg, ppo, p, dm, cfg, N,
                              R.MASTER_SEED, "CNN-MPC round 0")
        r = run_episodes(pol, p, n_episodes=n_ep)
        rows.append(dict(setting=name, round=0, n_rows=len(df),
                         val_r2=one.history["best_val_r2"],
                         mean_cost=r["mean_cost"], ci_lo=r["ci_lo"],
                         ci_hi=r["ci_hi"], ms_per_decision=r["ms_per_decision"]))
        for e, c in enumerate(r["costs"]):
            epi.append(dict(setting=name, round=0, episode=e, cost=float(c)))
        _p(f"  [dagger] {name:16s} round 0  rows={len(df):,}  "
           f"cost={r['mean_cost']:9.1f}")

        for rd in range(1, rounds + 1):
            t0 = time.perf_counter()
            collector = make_controller(name, one, ctg, ppo, p, dm, cfg, N,
                                        1234 + rd, "collector")
            new = collect_on_policy(p, collector, n_collect,
                                    n_counterfactual=4, epsilon=0.15,
                                    seed=7_000_000 + 100_000 * rd,
                                    episode_id_offset=10_000_000 * rd,
                                    K=R.CTG_K, gamma=R.CTG_GAMMA)
            df = pd.concat([df, new], ignore_index=True)
            _p(f"  [dagger] {name} round {rd}: collected {len(new):,} rows in "
               f"{time.perf_counter()-t0:.0f}s; total {len(df):,}")
            one = train_surrogate(df, p, target="cost", seed=42, verbose=False)
            ctg = train_surrogate(df, p, target=f"cost_to_go_K{R.CTG_K}",
                                  seed=42, verbose=False)
            pol = make_controller(name, one, ctg, ppo, p, dm, cfg, N,
                                  R.MASTER_SEED, f"CNN-MPC round {rd}")
            r = run_episodes(pol, p, n_episodes=n_ep)
            rows.append(dict(setting=name, round=rd, n_rows=len(df),
                             val_r2=one.history["best_val_r2"],
                             mean_cost=r["mean_cost"], ci_lo=r["ci_lo"],
                             ci_hi=r["ci_hi"],
                             ms_per_decision=r["ms_per_decision"]))
            for e, c in enumerate(r["costs"]):
                epi.append(dict(setting=name, round=rd, episode=e, cost=float(c)))
            _p(f"  [dagger] {name:16s} round {rd}  rows={len(df):,}  "
               f"R2={one.history['best_val_r2']:.4f}  cost={r['mean_cost']:9.1f}")
            with open(f"{ART}/dagger_{name}_r{rd}.pkl", "wb") as f:
                pickle.dump((one, ctg), f)
        df.to_parquet(f"{ART}/dagger_dataset_{name}.parquet")
    pd.DataFrame(rows).to_csv(f"{RES}/mitigation_dagger.csv", index=False)
    pd.DataFrame(epi).to_csv(f"{RES}/mitigation_dagger_episodes.csv", index=False)
    return pd.DataFrame(rows)


# =========================================================================== #
#  Stage: combined variant + re-run of the OOD diagnostics                    #
# =========================================================================== #

def stage_combo(settings, mcfg, kcfg, n_ep=250, N=200, rounds=DAGGER_ROUNDS):
    rows, epi = [], []
    for name in settings:
        p, df, ppo, ones, ctgs, dm = load_bits(name)
        cfg = mcfg[name]
        f = f"{ART}/dagger_{name}_r{rounds}.pkl"
        if not os.path.exists(f):
            continue
        with open(f, "rb") as fh:
            d_one, d_ctg = pickle.load(fh)
        # combined: DAgger-retrained member ensembled with the two offline members
        combo = EnsembleSurrogate([d_one, ones[1], ones[2]], kcfg[name]["kappa"])
        ensV = EnsembleSurrogate([d_ctg, ctgs[1], ctgs[2]], 0.0)
        pol = make_controller(name, combo, ensV, ppo, p, dm, cfg, N,
                              R.MASTER_SEED, "DAgger + conservative ensemble")
        r = run_episodes(pol, p, n_episodes=n_ep)
        rows.append(dict(setting=name, variant="DAgger + conservative ensemble",
                         N=N, mean_cost=r["mean_cost"], ci_lo=r["ci_lo"],
                         ci_hi=r["ci_hi"], ms_per_decision=r["ms_per_decision"],
                         ms_per_episode=r["ms_per_episode"]))
        for e, c in enumerate(r["costs"]):
            epi.append(dict(setting=name, variant="combo", episode=e,
                            seed=EVAL_SEED_BASE + e, cost=float(c)))
        _p(f"  [combo] {name:16s} {r['mean_cost']:9.1f}  "
           f"{r['ms_per_decision']:6.2f} ms")
    pd.DataFrame(rows).to_csv(f"{RES}/mitigation_combo.csv", index=False)
    pd.DataFrame(epi).to_csv(f"{RES}/mitigation_combo_episodes.csv", index=False)
    return pd.DataFrame(rows)


def stage_rank(settings, mcfg, kcfg, n_states=120, rounds=DAGGER_ROUNDS):
    """Re-run the ranking / OOD diagnostic for each mitigated surrogate."""
    from scim.policies import RandomFeasible
    frames = []
    for name in settings:
        p, df, ppo, ones, ctgs, dm = load_bits(name)
        cfg = mcfg[name]
        exhaustive = p["J"] <= 2
        rng = np.random.default_rng(5)

        variants = {"single (baseline)": (ones[0], ctgs[0]),
                    f"conservative ensemble (k={kcfg[name]['kappa']})":
                        (EnsembleSurrogate(ones, kcfg[name]["kappa"]),
                         EnsembleSurrogate(ctgs, 0.0))}
        f = f"{ART}/dagger_{name}_r{rounds}.pkl"
        if os.path.exists(f):
            with open(f, "rb") as fh:
                d_one, d_ctg = pickle.load(fh)
            variants[f"DAgger round {rounds}"] = (d_one, d_ctg)

        for vname, (sur, ter) in variants.items():
            pol = make_controller(name, sur, ter, ppo, p, dm, cfg, 200, 9, vname)
            own = run_episodes(pol, p, n_episodes=30, collect_states=True)["states"]
            own = [own[i] for i in rng.choice(len(own),
                                              min(n_states, len(own)), False)]
            fr = ranking_diagnostics(sur, ppo, p, own, exhaustive=exhaustive,
                                     tag=f"{vname} — own states")
            fr["setting"] = name
            fr["variant"] = vname
            frames.append(fr)
            _p(f"  [rank] {name:16s} {vname:40s} "
               f"rho={fr.spearman.mean():.3f} regret%={fr.regret_pct.mean():.2f}")
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(f"{RES}/mitigation_ranking_raw.csv", index=False)
    agg = (d.groupby(["setting", "variant"])
             .agg(n=("spearman", "size"), spearman=("spearman", "mean"),
                  top1=("top1", "mean"), top5pct=("top5pct", "mean"),
                  regret_pct=("regret_pct", "mean"),
                  norm_regret=("norm_regret", "mean"),
                  mae=("pred_mae", "mean"), mae_low=("pred_mae_low", "mean"))
             .reset_index())
    agg.to_csv(f"{RES}/mitigation_ranking.csv", index=False)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="kappa,ens,dagger,combo,rank")
    ap.add_argument("--settings", default="large_5w,small_bernoulli")
    a = ap.parse_args()
    sets = a.settings.split(",")
    todo = a.stage.split(",")
    mcfg = json.load(open(f"{ART}/mpc_config.json"))
    kcfg = None
    t0 = time.perf_counter()
    if "kappa" in todo:
        _p("== kappa sweep =="); kcfg = stage_kappa(sets, mcfg)
    if kcfg is None and os.path.exists(f"{ART}/kappa_config.json"):
        kcfg = json.load(open(f"{ART}/kappa_config.json"))
    if "ens" in todo:
        _p("== ensemble evaluation =="); stage_ens(sets, mcfg, kcfg)
    if "dagger" in todo:
        _p("== DAgger =="); stage_dagger(sets, mcfg, kcfg)
    if "combo" in todo:
        _p("== combined =="); stage_combo(sets, mcfg, kcfg)
    if "rank" in todo:
        _p("== ranking diagnostics =="); stage_rank(sets, mcfg, kcfg)
    _p(f"TOTAL {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
