#!/usr/bin/env python3
"""
Reproducibility driver for
"An Intelligent Model Predictive Control System Using Convolutional Neural
 Networks for Supply Chain Inventory Management"  (ARRAY-D-26-03790, revision 1)

Usage:  python3 run_all.py --stage all
        python3 run_all.py --stage data,ppo,cnn,tune,main,sweep,rank,seeds

Every stage caches its artefacts under artifacts/ so stages can be re-run
independently.  All randomness is seeded from MASTER_SEED.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from scim import env as E
from scim.datagen import add_cost_to_go, generate_dataset
from scim.evaluate import (EVAL_SEED_BASE, paired_comparison, ranking_diagnostics,
                           run_episodes)
from scim.models import train_surrogate
from scim.policies import (BaseStock, CNNMPC, CNNSSC, DataDrivenSQ, DRLBD,
                           EmpiricalDemandModel, ParamSQ, PPOProduction,
                           RandomFeasible, SeasonalHeuristic, StaticSQ)

MASTER_SEED = 20260819
N_EPISODES = 250
N_TRAIN_EPISODES = 5000
N_COUNTERFACTUAL = {"small_bernoulli": 4, "small_custom": 4, "large_5w": 4,
                    "large_10w": 4, "long_horizon_24": 2, "high_backorder": 2}
CTG_K, CTG_GAMMA = 3, 0.9
MPC_H, MPC_S = 3, 4

SETTINGS = ["small_bernoulli", "small_custom", "large_5w", "large_10w",
            "long_horizon_24", "high_backorder"]
CORE = ["small_bernoulli", "large_5w"]

ART, RES, FIG = "artifacts", "results", "figures"
for d in (ART, RES, FIG):
    os.makedirs(d, exist_ok=True)


def _p(*a):
    print(*a, flush=True)


def cache(name, fn, force=False):
    path = os.path.join(ART, name)
    if os.path.exists(path) and not force:
        with open(path, "rb") as f:
            return pickle.load(f)
    obj = fn()
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return obj


# =========================================================================== #
#  Stage 1 : offline dataset                                                  #
# =========================================================================== #

def stage_data(force=False):
    for name in SETTINGS:
        p = E.ALL_SETTINGS[name]
        path = os.path.join(ART, f"dataset_{name}.parquet")
        if os.path.exists(path) and not force:
            continue
        t0 = time.perf_counter()
        df = generate_dataset(p, n_episodes=N_TRAIN_EPISODES, master_seed=MASTER_SEED,
                              n_counterfactual=N_COUNTERFACTUAL[name])
        df = add_cost_to_go(df, K=CTG_K, gamma=CTG_GAMMA)
        df.to_parquet(path)
        _p(f"  [data] {name}: {len(df):,} rows in {time.perf_counter()-t0:.1f}s")


def load_df(name):
    return pd.read_parquet(os.path.join(ART, f"dataset_{name}.parquet"))


# =========================================================================== #
#  Stage 2 : PPO production agent                                             #
# =========================================================================== #

def stage_ppo(settings, force=False, iters=120, seeds=(42,)):
    for name in settings:
        p = E.ALL_SETTINGS[name]
        for sd in seeds:
            def build(name=name, p=p, sd=sd):
                t0 = time.perf_counter()
                agent = PPOProduction(p, seed=sd)
                hist = agent.train(n_iters=iters, seed=sd, verbose=True)
                _p(f"  [ppo] {name} seed={sd}: {time.perf_counter()-t0:.0f}s  "
                   f"first={hist[0]:.0f} last={np.mean(hist[-5:]):.0f}")
                return agent
            cache(f"ppo_{name}_s{sd}.pkl", build, force=force)


def get_ppo(name, sd=42):
    with open(os.path.join(ART, f"ppo_{name}_s{sd}.pkl"), "rb") as f:
        return pickle.load(f)


# =========================================================================== #
#  Stage 3 : surrogates                                                       #
# =========================================================================== #

def stage_cnn(settings, force=False, seeds=(42,)):
    for name in settings:
        p = E.ALL_SETTINGS[name]
        df = load_df(name)
        for sd in seeds:
            def one(df=df, p=p, sd=sd, name=name):
                _p(f"  [cnn] {name} seed={sd} one-step target")
                s1 = train_surrogate(df, p, target="cost", seed=sd)
                _p(f"  [cnn] {name} seed={sd} cost-to-go target (K={CTG_K})")
                s2 = train_surrogate(df, p, target=f"cost_to_go_K{CTG_K}", seed=sd)
                _p(f"        R2 one-step={s1.history['best_val_r2']:.4f}  "
                   f"cost-to-go={s2.history['best_val_r2']:.4f}")
                return s1, s2
            cache(f"cnn_{name}_s{sd}.pkl", one, force=force)


def get_cnn(name, sd=42):
    with open(os.path.join(ART, f"cnn_{name}_s{sd}.pkl"), "rb") as f:
        return pickle.load(f)


# =========================================================================== #
#  Stage 4 : tuning the classical policies                                    #
# =========================================================================== #

TUNE_SEED_BASE = 500_000            # disjoint from EVAL_SEED_BASE


def _score_params(kind, vals, p, n_ep=60):
    from scim.env import SupplyChainEnv
    pol = (ParamSQ(*vals) if kind == "sq" else BaseStock(*vals))
    env = SupplyChainEnv(p, seed=TUNE_SEED_BASE)
    tot = []
    for e in range(n_ep):
        obs = env.reset(seed=TUNE_SEED_BASE + e)
        c, done = 0.0, False
        while not done:
            x, z = pol.act(obs, env)
            obs, cc, done, _ = env.step(x, z, strict=True)
            c += cc
        tot.append(c)
    return float(np.mean(tot))


def stage_tune(settings, force=False):
    from scipy.optimize import differential_evolution
    out = {}
    path = os.path.join(ART, "tuned_params.json")
    if os.path.exists(path) and not force:
        return json.load(open(path))
    for name in settings:
        p = E.ALL_SETTINGS[name]
        b_sq = [(0, p["wh_cap"]), (0, p["wh_cap"]), (0, p["prod_max"])]
        b_bs = [(0, p["wh_cap"]), (0, p["wh_cap"]), (0, p["prod_max"])]
        t0 = time.perf_counter()
        r1 = differential_evolution(lambda v: _score_params("sq", v, p), b_sq,
                                    seed=MASTER_SEED, maxiter=25, popsize=10,
                                    tol=1e-3, polish=False, init="sobol")
        r2 = differential_evolution(lambda v: _score_params("bs", v, p), b_bs,
                                    seed=MASTER_SEED, maxiter=25, popsize=10,
                                    tol=1e-3, polish=False, init="sobol")
        out[name] = dict(
            tuned_sq=dict(s=round(float(r1.x[0]), 3), Q=round(float(r1.x[1]), 3),
                          x_target=round(float(r1.x[2]), 3),
                          train_cost=round(float(r1.fun), 2), nfev=int(r1.nfev)),
            base_stock=dict(s=round(float(r2.x[0]), 3), S=round(float(r2.x[1]), 3),
                            x_target=round(float(r2.x[2]), 3),
                            train_cost=round(float(r2.fun), 2), nfev=int(r2.nfev)),
            tuning=dict(method="differential evolution (SciPy)", maxiter=25,
                        popsize=10, init="sobol", seed=MASTER_SEED,
                        train_episodes=60, train_seed_base=TUNE_SEED_BASE,
                        seconds=round(time.perf_counter() - t0, 1)))
        _p(f"  [tune] {name}: sQ={out[name]['tuned_sq']}  BS={out[name]['base_stock']}")
    json.dump(out, open(path, "w"), indent=2)
    return out


# =========================================================================== #
#  Stage 4b : MPC hyper-parameter selection (horizon, proposal)               #
#             done on the TUNING seed block, never on the evaluation block    #
# =========================================================================== #

def stage_mpccfg(settings, force=False, n_ep=60, N=500):
    path = os.path.join(ART, "mpc_config.json")
    if os.path.exists(path) and not force:
        return json.load(open(path))
    out, rows = {}, []
    for name in settings:
        p = E.ALL_SETTINGS[name]
        df = load_df(name)
        ppo = get_ppo(name)
        s1, sctg = get_cnn(name)
        dm = EmpiricalDemandModel(df, p)
        best, bestv = None, np.inf
        for prop in ("uniform", "guided"):
            for H in (1, 2, 3, 4):
                for term in ((True,) if H > 1 else (True,)):
                    pol = (CNNSSC(s1, ppo, p, n_candidates=N, seed=77, proposal=prop)
                           if H == 1 else
                           CNNMPC(s1, sctg if term else None, ppo, p, dm,
                                  n_candidates=N, horizon=H, n_scenarios=MPC_S,
                                  gamma=CTG_GAMMA, seed=77, proposal=prop))
                    r = run_episodes(pol, p, n_episodes=n_ep,
                                     seed_base=TUNE_SEED_BASE)
                    rows.append(dict(setting=name, proposal=prop, horizon=H,
                                     terminal=term, val_cost=r["mean_cost"],
                                     ms_per_decision=r["ms_per_decision"]))
                    if r["mean_cost"] < bestv:
                        bestv, best = r["mean_cost"], dict(
                            proposal=prop, horizon=H, terminal=term,
                            val_cost=round(r["mean_cost"], 2))
        out[name] = best
        _p(f"  [mpccfg] {name}: {best}")
    json.dump(out, open(path, "w"), indent=2)
    pd.DataFrame(rows).to_csv(f"{RES}/mpc_horizon_ablation.csv", index=False)
    return out


# =========================================================================== #
#  Stage 5 : main paired evaluation                                           #
# =========================================================================== #

def build_policies(name, tuned, mcfg=None, n_small=200, n_large=500, sd=42):
    p = E.ALL_SETTINGS[name]
    df = load_df(name)
    ppo = get_ppo(name, sd)
    s1, sctg = get_cnn(name, sd)
    dm = EmpiricalDemandModel(df, p)
    tp = tuned[name]
    cfg = (mcfg or {}).get(name, dict(proposal="guided", horizon=3, terminal=True))
    pols = [
        RandomFeasible(seed=MASTER_SEED),
        StaticSQ(),
        ParamSQ(tp["tuned_sq"]["s"], tp["tuned_sq"]["Q"], tp["tuned_sq"]["x_target"],
                name="Tuned sQ (DE)"),
        BaseStock(tp["base_stock"]["s"], tp["base_stock"]["S"],
                  tp["base_stock"]["x_target"], name="Base-stock (s,S)"),
        DataDrivenSQ(df, p),
        SeasonalHeuristic(),
        ppo,
        DRLBD(ppo, p, n_scenarios=10, time_limit=2.0, seed=MASTER_SEED),
    ]
    for N in (n_small, n_large):
        pols.append(CNNSSC(s1, ppo, p, n_candidates=N, seed=MASTER_SEED,
                           proposal="uniform",
                           name=f"CNN-SSC one-step (N={N})"))
    H = int(cfg["horizon"])
    for N in (n_small, n_large):
        if H <= 1:
            pols.append(CNNSSC(s1, ppo, p, n_candidates=N, seed=MASTER_SEED,
                               proposal=cfg["proposal"],
                               name=f"CNN-MPC H=1 (N={N})"))
        else:
            pols.append(CNNMPC(s1, sctg if cfg["terminal"] else None, ppo, p, dm,
                               n_candidates=N, horizon=H, n_scenarios=MPC_S,
                               gamma=CTG_GAMMA, seed=MASTER_SEED,
                               proposal=cfg["proposal"],
                               name=f"CNN-MPC H={H} (N={N})"))
    return pols, ppo, s1, sctg, dm


def stage_main(settings, tuned, mcfg=None, force=False):
    rows, epi, pert, comps = [], [], [], []
    solver_docs = {}
    for name in settings:
        p = E.ALL_SETTINGS[name]
        pols, *_ = build_policies(name, tuned, mcfg)
        store = {}
        os.makedirs(os.path.join(ART, "eval_cache"), exist_ok=True)
        for pol in pols:
            t0 = time.perf_counter()
            lbl = getattr(pol, "name", pol.__class__.__name__)
            # policies that do not touch the surrogate are cached across re-runs
            cacheable = not isinstance(pol, (CNNSSC, CNNMPC))
            cpath = os.path.join(ART, "eval_cache",
                                 f"{name}__{lbl.replace('/', '_')}__{N_EPISODES}.pkl")
            if cacheable and os.path.exists(cpath) and not force:
                with open(cpath, "rb") as fh:
                    r, cached_stats = pickle.load(fh)
                if cached_stats is not None and isinstance(pol, DRLBD):
                    pol.stats = cached_stats
            else:
                r = run_episodes(pol, p, n_episodes=N_EPISODES)
                if cacheable:
                    with open(cpath, "wb") as fh:
                        pickle.dump((r, getattr(pol, "stats", None)), fh)
            store[r["policy"]] = r
            _p(f"  [main] {name:16s} {r['policy']:26s} "
               f"cost={r['mean_cost']:9.2f}+-{r['std_cost']:7.2f}  "
               f"{r['ms_per_decision']:7.2f} ms/dec  {r['ms_per_episode']:8.2f} ms/ep "
               f"({time.perf_counter()-t0:.0f}s)")
            for e, c in enumerate(r["costs"]):
                epi.append(dict(setting=name, policy=r["policy"], episode=e,
                                seed=EVAL_SEED_BASE + e, cost=float(c)))
            for t, c in r["per_timestep"].items():
                pert.append(dict(setting=name, policy=r["policy"], t=int(t),
                                 mean_cost=float(c)))
            comps.append(dict(setting=name, policy=r["policy"], **r["components"]))
            if isinstance(pol, DRLBD):
                st = pol.stats
                solver_docs[name] = dict(
                    solver=pol.solver_name, scenarios=pol.S,
                    time_limit_s=pol.time_limit, gap_rel=pol.gap_rel,
                    integer_vars_per_solve=int(np.mean(st["n_int_vars"])),
                    mean_build_ms=round(float(np.mean(st["build_ms"])), 3),
                    mean_solve_ms=round(float(np.mean(st["solve_ms"])), 3),
                    p95_solve_ms=round(float(np.percentile(st["solve_ms"], 95)), 3),
                    mean_ppo_ms=round(float(np.mean(st["ppo_ms"])), 4),
                    pct_optimal=round(100 * float(np.mean(
                        [s == "Optimal" for s in st["status"]])), 2))

        ref_sq = store["Static sQ (fixed)"]["costs"]
        ref_dr = store["DRLBD"]["costs"]
        best_cl = min(["Static sQ (fixed)", "Tuned sQ (DE)", "Base-stock (s,S)"],
                      key=lambda k: store[k]["mean_cost"])
        for lbl, r in store.items():
            a = r["costs"]
            row = dict(setting=name, policy=lbl, mean_cost=r["mean_cost"],
                       std_cost=r["std_cost"], median_cost=r["median_cost"],
                       ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
                       ms_per_decision=r["ms_per_decision"],
                       ms_per_decision_p95=r["ms_per_decision_p95"],
                       ms_per_episode=r["ms_per_episode"])
            for tag, ref in (("vs_staticSQ", ref_sq), ("vs_DRLBD", ref_dr),
                             ("vs_bestClassical", store[best_cl]["costs"])):
                pc = paired_comparison(a, ref)
                row[f"{tag}_pct"] = pc["pct_diff"]
                row[f"{tag}_ci"] = f"[{pc['pct_ci_lo']:.1f}, {pc['pct_ci_hi']:.1f}]"
                row[f"{tag}_p"] = pc["p_value"]
                row[f"{tag}_win"] = pc["win_rate"]
            row["best_classical"] = best_cl
            rows.append(row)

    pd.DataFrame(rows).to_csv(f"{RES}/main_comparison.csv", index=False)
    pd.DataFrame(epi).to_csv(f"{RES}/episode_level_costs.csv", index=False)
    pd.DataFrame(pert).to_csv(f"{RES}/per_timestep_costs.csv", index=False)
    pd.DataFrame(comps).to_csv(f"{RES}/cost_components.csv", index=False)
    json.dump(solver_docs, open(f"{RES}/milp_solver_report.json", "w"), indent=2)
    return pd.DataFrame(rows)


# =========================================================================== #
#  Stage 6 : sample-size sweep                                                #
# =========================================================================== #

SWEEP_N = [25, 50, 100, 200, 500, 1000, 2000, 5000]


def stage_sweep(settings, n_episodes=100, cand_seeds=(1, 2, 3)):
    rows = []
    for name in settings:
        p = E.ALL_SETTINGS[name]
        df = load_df(name)
        ppo = get_ppo(name)
        s1, sctg = get_cnn(name)
        dm = EmpiricalDemandModel(df, p)
        for N in SWEEP_N:
            for cs in cand_seeds:
                for kind in ("ssc", "mpc"):
                    pol = (CNNSSC(s1, ppo, p, n_candidates=N, seed=cs)
                           if kind == "ssc" else
                           CNNMPC(s1, sctg, ppo, p, dm, n_candidates=N,
                                  horizon=MPC_H, n_scenarios=MPC_S,
                                  gamma=CTG_GAMMA, seed=cs))
                    r = run_episodes(pol, p, n_episodes=n_episodes)
                    rows.append(dict(setting=name, controller=kind.upper(), N=N,
                                     cand_seed=cs, mean_cost=r["mean_cost"],
                                     std_cost=r["std_cost"], sem=r["sem"],
                                     ms_per_decision=r["ms_per_decision"],
                                     ms_per_episode=r["ms_per_episode"]))
            sub = [r for r in rows if r["setting"] == name and r["N"] == N]
            _p(f"  [sweep] {name:16s} N={N:5d}  "
               + "  ".join(f"{k['controller']}={k['mean_cost']:.1f}" for k in sub[-2:]))
    d = pd.DataFrame(rows)
    d.to_csv(f"{RES}/sample_size_sweep.csv", index=False)
    return d


# =========================================================================== #
#  Stage 7 : decision-quality / OOD diagnostics                               #
# =========================================================================== #

def stage_rank(settings, n_states=150):
    frames = []
    for name in settings:
        p = E.ALL_SETTINGS[name]
        df = load_df(name)
        ppo = get_ppo(name)
        s1, sctg = get_cnn(name)
        dm = EmpiricalDemandModel(df, p)
        exhaustive = p["J"] <= 2

        # (a) states visited by the behavioural policy  (in-distribution)
        beh = run_episodes(RandomFeasible(seed=3), p, n_episodes=40,
                           collect_states=True)["states"]
        rng = np.random.default_rng(5)
        beh = [beh[i] for i in rng.choice(len(beh), min(n_states, len(beh)), False)]
        f = ranking_diagnostics(s1, ppo, p, beh, exhaustive=exhaustive,
                                tag="behavioural states")
        f["setting"] = name
        frames.append(f)

        # (b) states visited by CNN-MPC itself  (out-of-distribution check)
        mpc = CNNMPC(s1, sctg, ppo, p, dm, n_candidates=200, horizon=MPC_H,
                     n_scenarios=MPC_S, gamma=CTG_GAMMA, seed=9)
        own = run_episodes(mpc, p, n_episodes=40, collect_states=True)["states"]
        own = [own[i] for i in rng.choice(len(own), min(n_states, len(own)), False)]
        f = ranking_diagnostics(s1, ppo, p, own, exhaustive=exhaustive,
                                tag="CNN-MPC states")
        f["setting"] = name
        frames.append(f)
        _p(f"  [rank] {name} done")

    d = pd.concat(frames, ignore_index=True)
    d.to_csv(f"{RES}/ranking_diagnostics_raw.csv", index=False)
    agg = (d.groupby(["setting", "tag"])
             .agg(n=("spearman", "size"),
                  spearman=("spearman", "mean"), kendall=("kendall", "mean"),
                  top1=("top1", "mean"), top5pct=("top5pct", "mean"),
                  top10=("top10", "mean"), regret=("regret", "mean"),
                  norm_regret=("norm_regret", "mean"),
                  regret_pct=("regret_pct", "mean"),
                  mae=("pred_mae", "mean"), mae_low=("pred_mae_low", "mean"))
             .reset_index())
    agg.to_csv(f"{RES}/ranking_diagnostics.csv", index=False)
    # regime breakdown
    d["phase"] = d.apply(
        lambda r: "peak" if r["regime_t"] % E.ALL_SETTINGS[r["setting"]]["P"]
        in (1, 2) else "off-peak", axis=1)
    (d.groupby(["setting", "tag", "phase"])[["spearman", "top1", "regret_pct",
                                             "pred_mae"]].mean().reset_index()
       .to_csv(f"{RES}/ranking_by_regime.csv", index=False))
    return agg


# =========================================================================== #
#  Stage 8 : multi-seed robustness                                            #
# =========================================================================== #

def stage_seeds(settings, seeds=(42, 43, 44), n_episodes=150):
    rows = []
    for name in settings:
        p = E.ALL_SETTINGS[name]
        df = load_df(name)
        dm = EmpiricalDemandModel(df, p)
        for sd in seeds:
            ppo = get_ppo(name, sd)
            s1, sctg = get_cnn(name, sd)
            for cs in (1, 2):
                for kind, pol in (
                        ("CNN-SSC", CNNSSC(s1, ppo, p, n_candidates=500, seed=cs)),
                        ("CNN-MPC", CNNMPC(s1, sctg, ppo, p, dm, n_candidates=500,
                                           horizon=MPC_H, n_scenarios=MPC_S,
                                           gamma=CTG_GAMMA, seed=cs))):
                    r = run_episodes(pol, p, n_episodes=n_episodes)
                    rows.append(dict(setting=name, controller=kind,
                                     train_seed=sd, cand_seed=cs,
                                     val_r2=s1.history["best_val_r2"],
                                     mean_cost=r["mean_cost"], sem=r["sem"]))
            _p(f"  [seeds] {name} train_seed={sd} done")
    d = pd.DataFrame(rows)
    d.to_csv(f"{RES}/multiseed_robustness.csv", index=False)
    return d


# =========================================================================== #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--settings", default=",".join(SETTINGS))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    stages = SETTINGS if a.stage == "all" else None
    todo = ("data,ppo,cnn,tune,mpccfg,main,sweep,rank,seeds".split(",")
            if a.stage == "all" else a.stage.split(","))
    sets = a.settings.split(",")
    t00 = time.perf_counter()
    if "data" in todo:
        _p("== stage: data =="); stage_data(force=a.force)
    if "ppo" in todo:
        _p("== stage: ppo =="); stage_ppo(sets, force=a.force)
    if "cnn" in todo:
        _p("== stage: cnn =="); stage_cnn(sets, force=a.force)
    tuned = None
    if "tune" in todo:
        _p("== stage: tune =="); tuned = stage_tune(sets, force=a.force)
    if tuned is None and os.path.exists(os.path.join(ART, "tuned_params.json")):
        tuned = json.load(open(os.path.join(ART, "tuned_params.json")))
    mcfg = None
    if "mpccfg" in todo:
        _p("== stage: mpccfg =="); mcfg = stage_mpccfg(sets, force=a.force)
    if mcfg is None and os.path.exists(os.path.join(ART, "mpc_config.json")):
        mcfg = json.load(open(os.path.join(ART, "mpc_config.json")))
    if "main" in todo:
        _p("== stage: main =="); stage_main(sets, tuned, mcfg)
    if "sweep" in todo:
        _p("== stage: sweep =="); stage_sweep([s for s in sets if s in CORE])
    if "rank" in todo:
        _p("== stage: rank =="); stage_rank(sets)
    if "seeds" in todo:
        _p("== stage: seeds =="); stage_seeds([s for s in sets if s in CORE])
    _p(f"TOTAL {time.perf_counter()-t00:.0f}s")


if __name__ == "__main__":
    main()
