"""
Evaluation protocol.

Reviewer 1 comment 7 / Reviewer 2 (statistical robustness):
  * every policy is evaluated on the SAME held-out demand trajectories
    (common random numbers: episode e always uses env seed EVAL_SEED_BASE + e);
  * candidate-sampling randomness uses a SEPARATE, policy-specific stream so
    that the demand path is identical while the search is genuinely stochastic;
  * paired differences are reported with bootstrap 95 % CIs and a Wilcoxon
    signed-rank test;
  * episode-level costs are written out in full.

Reviewer 1 comment 8 (timing):
  * per-decision and per-episode times are both recorded, after warm-up, with
    the module breakdown (production / candidate sampling / scoring, or
    production / MILP build / MILP solve).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats as sps

from .env import SupplyChainEnv, FeasibleSampler

EVAL_SEED_BASE = 900_000


def run_episodes(policy, params, n_episodes=250, seed_base=EVAL_SEED_BASE,
                 warmup=3, collect_states=False):
    """Roll a policy over a fixed block of demand trajectories."""
    env = SupplyChainEnv(params, seed=seed_base)

    # warm-up (JIT / cache / lazy allocation) so timings are not polluted
    for w in range(warmup):
        obs = env.reset(seed=seed_base - 1000 - w)
        done = False
        while not done:
            x, z = policy.act(obs, env)
            obs, _, done, _ = env.step(x, z, strict=True)

    ep_costs, ep_ms, dec_ms, per_t, states = [], [], [], [], []
    comp = dict(prod=0.0, var_log=0.0, fix_log=0.0, hold_f=0.0, hold_w=0.0, back=0.0)
    for e in range(n_episodes):
        obs = env.reset(seed=seed_base + e)
        tot, done, t_ep = 0.0, False, 0.0
        while not done:
            t_step = env.t
            if collect_states:
                states.append(dict(episode=e, t=t_step,
                                   factory=int(env.factory_stock),
                                   wh=env.wh_stocks.copy(),
                                   hist=np.stack(list(env.demand_history)).copy()))
            t0 = time.perf_counter()
            x, z = policy.act(obs, env)
            dt = (time.perf_counter() - t0) * 1e3
            dec_ms.append(dt)
            t_ep += dt
            obs, c, done, info = env.step(x, z, strict=True)
            tot += c
            per_t.append((t_step, c))
            for k in comp:
                comp[k] += info[k]
        ep_costs.append(tot)
        ep_ms.append(t_ep)

    arr = np.array(ep_costs)
    pt = pd.DataFrame(per_t, columns=["t", "cost"]).groupby("t")["cost"].mean()
    res = dict(policy=getattr(policy, "name", policy.__class__.__name__),
               setting=params["setting_name"],
               mean_cost=float(arr.mean()), std_cost=float(arr.std(ddof=1)),
               median_cost=float(np.median(arr)),
               min_cost=float(arr.min()), max_cost=float(arr.max()),
               sem=float(arr.std(ddof=1) / np.sqrt(len(arr))),
               ci_lo=float(arr.mean() - 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))),
               ci_hi=float(arr.mean() + 1.96 * arr.std(ddof=1) / np.sqrt(len(arr))),
               ms_per_episode=float(np.mean(ep_ms)),
               ms_per_decision=float(np.mean(dec_ms)),
               ms_per_decision_p95=float(np.percentile(dec_ms, 95)),
               n_episodes=len(arr), n_decisions=len(dec_ms),
               costs=arr, per_timestep=pt,
               components={k: v / len(arr) for k, v in comp.items()})
    if collect_states:
        res["states"] = states
    return res


# --------------------------------------------------------------------------- #
#  Paired statistics                                                          #
# --------------------------------------------------------------------------- #

def paired_comparison(a: np.ndarray, b: np.ndarray, n_boot=10000, seed=7):
    """Paired difference a - b with a bootstrap CI and a Wilcoxon test."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        w = sps.wilcoxon(a, b, zero_method="zsplit")
        pval, wstat = float(w.pvalue), float(w.statistic)
    except ValueError:
        pval, wstat = float("nan"), float("nan")
    pooled = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    return dict(mean_diff=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi),
                pct_diff=float(100 * d.mean() / np.mean(b)),
                pct_ci_lo=float(100 * lo / np.mean(b)),
                pct_ci_hi=float(100 * hi / np.mean(b)),
                wilcoxon_stat=wstat, p_value=pval,
                cohens_d=float(d.mean() / pooled) if pooled > 0 else float("nan"),
                win_rate=float((d < 0).mean()))


# --------------------------------------------------------------------------- #
#  Decision-quality diagnostics  (Reviewer 1 comment 6, Reviewer 2)           #
# --------------------------------------------------------------------------- #

def true_expected_cost(env, x, cands, n_demand=64, rng=None):
    """Monte-Carlo expected one-step cost of every candidate at the current state."""
    rng = rng or np.random.default_rng(0)
    dem = np.array([env.generate_demand(env.t, rng=rng) for _ in range(n_demand)])
    fs, ws = env.factory_stock, env.wh_stocks
    A = min(fs + int(x), env.factory_cap)
    z = np.asarray(cands, dtype=np.int64)                    # (M,J)
    fs_after = A - z.sum(1)                                  # (M,)
    y = np.ceil(z / env.vehicle_cap).sum(1)
    base = (env.prod_cost * x + env.var_logistic * z.sum(1)
            + env.fixed_logistic * y + env.factory_sc * np.maximum(fs_after, 0))
    filled = np.minimum(ws[None] + z, env.wh_cap)            # (M,J)
    inv = filled[:, None, :] - dem[None, :, :]               # (M,n,J)
    hold = env.wh_sc * np.maximum(inv, 0).sum(2).mean(1)
    back = env.backorder_cost * np.abs(np.minimum(inv, 0)).sum(2).mean(1)
    return base + hold + back


def ranking_diagnostics(surrogate, ppo, params, states, n_cand=512,
                        exhaustive=False, seed=11, n_demand=64, tag=""):
    """Spearman rho, top-k accuracy and regret of the surrogate's choice."""
    env = SupplyChainEnv(params, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for st in states:
        env.factory_stock = st["factory"]
        env.wh_stocks = st["wh"].copy()
        env.t = st["t"]
        import collections as _c
        env.demand_history = _c.deque([h.copy() for h in st["hist"]], maxlen=env.tau)
        obs = env._obs()
        x = ppo.production(obs)

        smp = FeasibleSampler(env.headroom(), env.availability(x))
        full = smp.enumerate_all(cap=100000) if exhaustive else None
        if full is not None and len(full) > 1:
            cands, mode = full, "exhaustive"
        else:
            cands = np.unique(smp.sample(n_cand, rng), axis=0)
            mode = "sampled"
        if len(cands) < 2:
            continue

        true_c = true_expected_cost(env, x, cands, n_demand=n_demand, rng=rng)
        hist = np.stack(list(env.demand_history))[::-1].astype(np.float32)
        M = len(cands)
        ds = np.repeat(hist[None], M, axis=0)
        dense = np.concatenate([
            np.full((M, 1), env.factory_stock, np.float32),
            np.repeat(env.wh_stocks[None], M, 0).astype(np.float32),
            np.full((M, 1), env.t, np.float32),
            np.full((M, 1), x, np.float32),
            cands.astype(np.float32)], axis=1)
        pred = surrogate.score(ds, dense)

        order_true = np.argsort(true_c)
        best_true = true_c[order_true[0]]
        worst_true = true_c[order_true[-1]]
        pick = int(np.argmin(pred))
        rho = sps.spearmanr(pred, true_c).statistic
        k5 = max(1, int(0.05 * M))
        rows.append(dict(
            regime_t=st["t"], mode=mode, n_candidates=M, tag=tag,
            spearman=float(rho),
            kendall=float(sps.kendalltau(pred, true_c).statistic),
            top1=float(pick == order_true[0]),
            top5pct=float(pick in set(order_true[:k5].tolist())),
            top10=float(pick in set(order_true[:min(10, M)].tolist())),
            regret=float(true_c[pick] - best_true),
            norm_regret=float((true_c[pick] - best_true) /
                              max(worst_true - best_true, 1e-9)),
            regret_pct=float(100 * (true_c[pick] - best_true) / max(best_true, 1e-9)),
            pred_mae=float(np.abs(pred - true_c).mean()),
            # error restricted to the cheapest decile, where ranking matters
            pred_mae_low=float(np.abs(pred[order_true[:max(1, M // 10)]]
                                      - true_c[order_true[:max(1, M // 10)]]).mean()),
            best_true=float(best_true), chosen_true=float(true_c[pick])))
    return pd.DataFrame(rows)
