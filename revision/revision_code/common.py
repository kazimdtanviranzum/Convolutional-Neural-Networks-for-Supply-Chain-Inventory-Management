"""Shared helpers and the additional controllers used in the revision."""
from __future__ import annotations

import json
import math
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats as sps

import safeload
from scim import env as E
from scim.env import FeasibleSampler, SupplyChainEnv, canonical_candidates
from scim.policies import (BaseStock, CNNMPC, CNNSSC, DataDrivenSQ, DRLBD,
                           EmpiricalDemandModel, ParamSQ, PPOProduction,
                           RandomFeasible, SeasonalHeuristic, StaticSQ,
                           _dense_features, _greedy_fill_vec, guided_pool)

ART = "artifacts"
RES = "results"
SETTINGS = ["small_bernoulli", "small_custom", "large_5w", "large_10w",
            "long_horizon_24", "high_backorder"]
MASTER_SEED = 20260819
EVAL_BASE = 900_000
TUNE_BASE = 500_000
MPC_S, GAMMA = 4, 0.9

MCFG = json.load(open(f"{ART}/mpc_config.json"))
_T14 = pd.read_csv("out/T14_tuned_parameters.csv")


def tuned(name):
    g = _T14[_T14.setting == name]
    sq = g[g.policy == "Tuned (s,Q)"].iloc[0]
    bs = g[g.policy == "Base-stock (s,S)"].iloc[0]
    return dict(sq=(sq.s, sq.Q, sq.x_target), bs=(bs.s, bs.S, bs.x_target))


def P(name):
    return E.ALL_SETTINGS[name]


_df_cache = {}


def df_of(name):
    if name not in _df_cache:
        _df_cache[name] = pd.read_parquet(f"{ART}/dataset_{name}.parquet")
    return _df_cache[name]


def ppo_of(name, sd=42):
    return safeload.load(f"{ART}/ppo_{name}_s{sd}.pkl")


def cnn_of(name, sd=42):
    return safeload.load(f"{ART}/cnn_{name}_s{sd}.pkl")


def dagger_of(name, rd):
    return safeload.load(f"{ART}/dagger_{name}_r{rd}.pkl")


# --------------------------------------------------------------------------- #
#  Demand pmfs                                                                 #
# --------------------------------------------------------------------------- #

def noise_pmf(p):
    nt = p["noise_type"]
    if nt == "bernoulli":
        return np.array([0.5, 0.5])
    if nt == "custom":
        v = np.zeros(6); v[0] = v[5] = 0.5; return v
    if nt == "negbinomial":
        k = np.arange(0, 80)
        v = sps.nbinom.pmf(k, 3, 0.7)
    elif nt == "poisson":
        k = np.arange(0, 60)
        v = sps.poisson.pmf(k, 1.5)
    v = v / v.sum()
    return v


def true_pmf(p, t):
    """pmf of d_j(t) as an array indexed by demand value 0..dmax."""
    env = SupplyChainEnv(p, seed=0)
    base = env.seasonal_base(t)
    nz = noise_pmf(p)
    out = np.zeros(base + len(nz))
    out[base:] = nz
    return out


def fitted_pmf(dm: EmpiricalDemandModel, t):
    pool = dm.pool[t % dm.P]
    v = np.bincount(pool.astype(np.int64))
    return v / v.sum()


class StageCost:
    """Closed-form expected warehouse cost g_t(y) = E[hw (y-d)^+ + b (d-y)^+]
    for post-shipment level y, under a per-period pmf (true or fitted)."""

    def __init__(self, p, pmf_fn, ymin=-400):
        self.p = p
        self.ymin = ymin
        self.ymax = p["wh_cap"]
        self.tables = {}
        self.pmf_fn = pmf_fn
        ys = np.arange(ymin, self.ymax + 1)
        self.ys = ys
        for t in range(p["T"] + 5):
            pmf = pmf_fn(t)
            d = np.arange(len(pmf))
            diff = ys[:, None] - d[None, :]
            g = (p["wh_storage_cost"] * np.maximum(diff, 0)
                 + p["backorder_cost"] * np.maximum(-diff, 0)) @ pmf
            self.tables[t] = g

    def g(self, t, y):
        y = np.clip(np.asarray(y, dtype=np.int64), self.ymin, self.ymax)
        return self.tables[t][y - self.ymin]

    def full_expected(self, t, fs, ws, x, z):
        """Expected Eq. (6) cost for batches: fs (B,), ws (B,J), x (B,), z (B,J)."""
        p = self.p
        A = np.minimum(fs + x, p["factory_cap"])
        fs_after = A - z.sum(1)
        y = np.minimum(ws + z, p["wh_cap"])
        return (p["prod_cost"] * x + p["var_logistic_cost"] * z.sum(1)
                + p["fixed_logistic_cost"] * np.ceil(z / p["vehicle_cap"]).sum(1)
                + p["factory_storage_cost"] * np.maximum(fs_after, 0)
                + self.g(t, y).sum(1))


def realized_cost(p, fs, ws, x, z, d):
    A = np.minimum(fs + x, p["factory_cap"])
    fs_after = A - z.sum(1)
    inv = np.minimum(ws + z, p["wh_cap"]) - d
    return (p["prod_cost"] * x + p["var_logistic_cost"] * z.sum(1)
            + p["fixed_logistic_cost"] * np.ceil(z / p["vehicle_cap"]).sum(1)
            + p["factory_storage_cost"] * np.maximum(fs_after, 0)
            + p["wh_storage_cost"] * np.maximum(inv, 0).sum(1)
            + p["backorder_cost"] * np.maximum(-inv, 0).sum(1))


# --------------------------------------------------------------------------- #
#  Exact one-step shipping by dynamic programming over the budget              #
# --------------------------------------------------------------------------- #

def dp_ship(per_wh_cost, h, A):
    """min sum_j f_j(z_j) s.t. sum z_j <= A, 0<=z_j<=h_j  (exact, O(J*A*max h)).
    per_wh_cost[j] is an array f_j(0..h_j)."""
    J = len(h)
    INF = 1e18
    F = np.zeros((J + 1, A + 1))
    arg = np.zeros((J, A + 1), dtype=np.int64)
    for j in range(J - 1, -1, -1):
        fj = per_wh_cost[j]
        best = np.full(A + 1, INF)
        ba = np.zeros(A + 1, dtype=np.int64)
        for v in range(0, min(int(h[j]), A) + 1):
            cand = np.full(A + 1, INF)
            cand[v:] = fj[v] + F[j + 1, : A + 1 - v]
            m = cand < best - 1e-12
            best[m] = cand[m]
            ba[m] = v
        F[j] = best
        arg[j] = ba
    z = np.zeros(J, dtype=np.int64)
    a = A
    for j in range(J):
        z[j] = arg[j, a]
        a -= z[j]
    return z, F[0, A]


class ExactShip:
    """Production from a given rule; shipping = exact minimiser of the expected
    one-step cost (closed form), solved by DP over the factory budget.

    mode='expected'  : expectation under a per-period pmf (fitted or true)
    mode='saa'       : sample average over S scenarios drawn exactly as the
                       DRLBD MILP draws them (replicates the MILP objective)
    """

    def __init__(self, prod_fn, p, stage=None, mode="expected", S=10, seed=0,
                 include_factory_holding=True, name="Exact one-step DP"):
        self.prod_fn, self.p, self.stage, self.mode = prod_fn, p, stage, mode
        self.S = S
        self.rng = np.random.default_rng(seed)
        self.fh = include_factory_holding
        self.name = name
        self.timing = []

    def act(self, obs, env):
        t0 = time.perf_counter()
        x = self.prod_fn(obs, env)
        p = self.p
        h = env.headroom()
        A = env.availability(x)
        V = p["vehicle_cap"]
        fcs = []
        if self.mode == "saa":
            r = np.random.default_rng(int(self.rng.integers(0, 2 ** 31 - 1)))
            dem = np.array([env.generate_demand(env.t, rng=r) for _ in range(self.S)])
        for j in range(env.J):
            v = np.arange(0, int(h[j]) + 1)
            base = p["var_logistic_cost"] * v + p["fixed_logistic_cost"] * np.ceil(v / V)
            if self.fh:
                base = base - p["factory_storage_cost"] * v
            y = env.wh_stocks[j] + v
            if self.mode == "expected":
                rec = self.stage.g(env.t, y)
            else:
                diff = y[:, None] - dem[None, :, j]
                rec = (p["wh_storage_cost"] * np.maximum(diff, 0)
                       + p["backorder_cost"] * np.maximum(-diff, 0)).mean(1)
            fcs.append(base + rec)
        z, _ = dp_ship(fcs, h, A)
        self.timing.append((time.perf_counter() - t0) * 1e3)
        return x, z


# --------------------------------------------------------------------------- #
#  Direct-cost receding-horizon controllers (same pool, H, M, demand model)    #
# --------------------------------------------------------------------------- #

class DirectCostMPC(CNNMPC):
    """CNN-MPC with the stage-cost surrogate replaced by Eq. (6).

    cost='saa'      : realised Eq. (6) cost averaged over the M shared paths
                      (stage 0 uses the first-period draws of the same paths)
    cost='expected' : closed-form expected stage cost under the fitted pmf
    The rollout policy, pool, horizon, M, fitted demand model and terminal
    value network are identical to CNN-MPC.
    """

    def __init__(self, terminal, ppo, params, demand_model, stage, cost="saa",
                 **kw):
        super().__init__(None, terminal, ppo, params, demand_model, **kw)
        self.stage, self.cost = stage, cost

    def act(self, obs, env):
        t_all = time.perf_counter()
        p = self.params
        J = env.J
        x0 = self.ppo.production(obs)
        cands = self._pool(env, x0)
        M = len(cands)
        hist0 = np.stack(list(env.demand_history))[::-1].astype(np.float32)
        S = self.S
        steps_left = env.T - env.t - 1
        H = min(self.H, steps_left + 1)
        # common demand paths
        d0 = np.tile(self.dm.sample(env.t, (S, J), self.rng), (M, 1)).astype(np.int64)
        fs_init = np.full(M, env.factory_stock, dtype=np.int64)
        ws_init = np.repeat(env.wh_stocks[None], M, 0)
        xv = np.full(M, x0, dtype=np.int64)
        if self.cost == "expected":
            total = self.stage.full_expected(env.t, fs_init, ws_init, xv, cands)
        else:
            c0 = realized_cost(p, np.repeat(fs_init, S), np.repeat(ws_init, S, 0),
                               np.repeat(xv, S), np.repeat(cands, S, 0), d0)
            total = c0.reshape(M, S).mean(1)
        if H > 1 or (steps_left > 0 and self.term is not None and self.H > 1):
            fs = (np.minimum(env.factory_stock + x0, p["factory_cap"]) - cands.sum(1))
            fs = np.repeat(fs, S).astype(np.int64)
            ws = np.repeat(np.minimum(env.wh_stocks[None] + cands, p["wh_cap"]), S, 0)
            ws = ws - d0
            hist = np.concatenate([d0[:, None, :].astype(np.float32),
                                   np.repeat(hist0[None], M * S, 0)[:, :-1, :]], 1)
            fut = np.zeros(M * S)
            s_trig = float(p["D"])
            for k in range(1, H):
                tk = env.t + k
                xk, zk = _greedy_fill_vec(fs, ws, p["wh_cap"], p["factory_cap"],
                                          p["prod_max"], s_trig)
                dk = np.tile(self.dm.sample(tk, (S, J), self.rng), (M, 1)).astype(np.int64)
                if self.cost == "expected":
                    ck = self.stage.full_expected(tk, fs, ws, xk, zk)
                else:
                    ck = realized_cost(p, fs, ws, xk, zk, dk)
                fut += (self.gamma ** k) * ck
                fs = np.minimum(fs + xk, p["factory_cap"]) - zk.sum(1)
                ws = np.minimum(ws + zk, p["wh_cap"]) - dk
                hist = np.concatenate([dk[:, None, :].astype(np.float32), hist[:, :-1, :]], 1)
            if self.term is not None and env.t + H < env.T:
                tk = min(env.t + H, env.T - 1)
                xk, zk = _greedy_fill_vec(fs, ws, p["wh_cap"], p["factory_cap"],
                                          p["prod_max"], s_trig)
                dense = _dense_features(fs.astype(np.float32), ws.astype(np.float32), tk,
                                        xk.astype(np.float32), zk.astype(np.float32))
                fut += (self.gamma ** H) * self.term.score(hist, dense)
            total = total + fut.reshape(M, S).mean(1)
        self.timing["total_ms"].append((time.perf_counter() - t_all) * 1e3)
        return x0, cands[int(np.argmin(total))]


class AnchorsOnlyMPC(CNNMPC):
    def _pool(self, env, x):
        return canonical_candidates(env, x)


class AnchorsOnlySSC(CNNSSC):
    def _pool(self, env, x):
        return canonical_candidates(env, x)


class NewsvendorBaseStock:
    """Time-varying order-up-to rule: S_j(t) = critical fractile b/(b+h) of the
    fitted demand distribution for period t; lot-for-lot production."""
    name = "Newsvendor base-stock (time-varying)"

    def __init__(self, p, dm):
        cr = p["backorder_cost"] / (p["backorder_cost"] + p["wh_storage_cost"])
        self.S = {}
        for t in range(p["T"]):
            pmf = fitted_pmf(dm, t)
            self.S[t] = int(np.searchsorted(np.cumsum(pmf), cr - 1e-12))
        self.p = p

    def act(self, obs, env):
        S = min(self.S[env.t], self.p["wh_cap"])
        need = np.minimum(env.headroom(), np.maximum(0, S - env.wh_stocks))
        x = int(np.clip(int(need.sum()) - env.factory_stock, 0, env.prod_max))
        return x, env.project_feasible(x, need)


def ppo_prod(ppo):
    return lambda obs, env: ppo.production(obs)


def bs_prod(s, S, xt):
    def f(obs, env):
        need = np.maximum(0, int(round(S)) - env.wh_stocks)
        z = np.where(env.wh_stocks < s, need, 0)
        return int(np.clip(int(z.sum()) - env.factory_stock + int(round(xt)), 0, env.prod_max))
    return f


class Combo:
    """Production rule x shipping rule (for the factorial experiment)."""

    def __init__(self, prod_fn, ship_fn, name):
        self.prod_fn, self.ship_fn, self.name = prod_fn, ship_fn, name

    def act(self, obs, env):
        x = self.prod_fn(obs, env)
        return x, self.ship_fn(obs, env, x)


def greedy_ship(obs, env, x):
    return PPOProduction._train_ship(env, x)


def bs_ship(s, S):
    def f(obs, env, x):
        need = np.maximum(0, int(round(S)) - env.wh_stocks)
        z = np.where(env.wh_stocks < s, need, 0).astype(np.int64)
        return env.project_feasible(x, z)
    return f


class FixedProdWrapper:
    """Feeds a fixed production rule into a PPO-shaped interface."""

    def __init__(self, prod_fn):
        self.prod_fn = prod_fn
        self._env = None

    def production(self, obs):
        return self.prod_fn(obs, self._env)


class WithProd:
    """Wrap a controller that calls self.ppo.production(obs) so that it uses an
    arbitrary production rule instead."""

    def __init__(self, ctrl, prod_fn, name):
        self.ctrl, self.name = ctrl, name
        self.fp = FixedProdWrapper(prod_fn)
        ctrl.ppo = self.fp

    def act(self, obs, env):
        self.fp._env = env
        return self.ctrl.act(obs, env)


# --------------------------------------------------------------------------- #
#  Evaluation with operational KPIs                                            #
# --------------------------------------------------------------------------- #

def evaluate(policy, p, n_episodes=250, seed_base=EVAL_BASE, warmup=3,
             env_cls=SupplyChainEnv, collect_states=False, on_decision=None):
    env = env_cls(p, seed=seed_base)
    for w in range(warmup):
        obs = env.reset(seed=seed_base - 1000 - w)
        done = False
        while not done:
            x, z = policy.act(obs, env)
            obs, _, done, _ = env.step(x, z, strict=True)
    costs, dec_ms = [], []
    comp = dict(prod=0.0, var_log=0.0, fix_log=0.0, hold_f=0.0, hold_w=0.0, back=0.0)
    served = dem_tot = bo_events = cells = ships = veh = 0
    inv_onhand = []
    states = []
    for e in range(n_episodes):
        obs = env.reset(seed=seed_base + e)
        tot, done = 0.0, False
        while not done:
            if collect_states:
                states.append(dict(episode=e, t=int(env.t), factory=int(env.factory_stock),
                                   wh=env.wh_stocks.copy(),
                                   hist=np.stack(list(env.demand_history)).copy()))
            pre = env.wh_stocks.copy()
            t0 = time.perf_counter()
            x, z = policy.act(obs, env)
            dec_ms.append((time.perf_counter() - t0) * 1e3)
            if on_decision is not None:
                on_decision(env, x, z)
            avail = np.maximum(np.minimum(pre + z, env.wh_cap), 0)
            obs, c, done, info = env.step(x, z, strict=True)
            d = info["demand"]
            served += int(np.minimum(d, avail).sum())
            dem_tot += int(d.sum())
            bo_events += int((env.wh_stocks < 0).sum())
            cells += env.J
            ships += int((z > 0).sum())
            veh += info["vehicles"]
            inv_onhand.append(env.factory_stock + np.maximum(env.wh_stocks, 0).sum())
            tot += c
            for k in comp:
                comp[k] += info[k]
        costs.append(tot)
    a = np.array(costs)
    n = len(a)
    res = dict(policy=getattr(policy, "name", type(policy).__name__),
               setting=p["setting_name"], mean_cost=a.mean(), std_cost=a.std(ddof=1),
               ci_lo=a.mean() - 1.96 * a.std(ddof=1) / math.sqrt(n),
               ci_hi=a.mean() + 1.96 * a.std(ddof=1) / math.sqrt(n),
               ms_per_decision=float(np.mean(dec_ms)),
               ms_p95=float(np.percentile(dec_ms, 95)),
               ms_per_episode=float(np.sum(dec_ms) / n),
               fill_rate=served / max(dem_tot, 1),
               backorder_freq=bo_events / max(cells, 1),
               avg_onhand=float(np.mean(inv_onhand)),
               shipments_per_ep=ships / n, vehicles_per_ep=veh / n,
               costs=a)
    for k, v in comp.items():
        res["c_" + k] = v / n
    if collect_states:
        res["states"] = states
    return res


def paired(a, b, n_boot=10000, seed=7):
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        pv = float(sps.wilcoxon(a, b, zero_method="zsplit").pvalue)
    except ValueError:
        pv = float("nan")
    mb = np.mean(b)
    return dict(diff=d.mean(), pct=100 * d.mean() / mb, pct_lo=100 * lo / mb,
                pct_hi=100 * hi / mb, p=pv, win=float((d < 0).mean()))


def row_of(r, extra=None):
    out = {k: v for k, v in r.items() if k not in ("costs", "states")}
    if extra:
        out.update(extra)
    return out


def make_cnn_controller(name, one, ctg, ppo, p, dm, N, seed, label, cfg=None):
    cfg = cfg or MCFG[name]
    H = int(cfg["horizon"])
    if H <= 1:
        return CNNSSC(one, ppo, p, n_candidates=N, seed=seed, proposal=cfg["proposal"],
                      name=label)
    return CNNMPC(one, ctg, ppo, p, dm, n_candidates=N, horizon=H, n_scenarios=MPC_S,
                  gamma=GAMMA, seed=seed, proposal=cfg["proposal"], name=label)
