"""
Offline dataset generation for the CNN cost predictor.

Reviewer 1 comment 11 asks for the exact behavioural-policy composition, the
demand-generation equations, seeds, and the normalisation procedure.  Everything
is specified here.

BEHAVIOURAL POLICY MIXTURE  (episode-level mixture, fixed proportions)
----------------------------------------------------------------------
   40 %  Uniform      : x ~ U{0..X_max};  z ~ Uniform over A(s,x)  (exact sampler)
   25 %  Greedy fill  : x covers next-period seasonal demand; z fills head-room
   20 %  (s,Q) rule   : s = D, Q = X_max // 2, with random +-30 % jitter on both
   15 %  Perturbed    : greedy fill action perturbed by integer noise, then
                        projected back onto A(s,x)

Every episode's behavioural class is drawn from a dedicated RNG stream so the
mixture is exactly reproducible from the master seed.

Stored per (episode, step) row
------------------------------
   inputs available at decision time   : factory stock, warehouse stocks,
                                         demand lags 1..tau, timestep,
                                         production x, shipments z
   realised-after-the-fact quantities  : demand d(t), cost c(t) and its five
                                         components, next state, done flag
The realised demand d(t) is stored ONLY to compute the regression target c(t);
it never enters the feature vector (see FEATURE_COLS in models.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .env import SupplyChainEnv, FeasibleSampler

BEHAVIOUR_MIX = [("uniform", 0.40), ("greedy", 0.25), ("sq", 0.20), ("noisy", 0.15)]


def _greedy_action(env: SupplyChainEnv, rng, jitter=0.0):
    nxt = np.mean([env.seasonal_base(env.t + k) for k in (0, 1)])
    need = max(0.0, 1.2 * nxt * env.J - env.factory_stock)
    x = int(np.clip(round(need), 0, env.prod_max))
    h = env.headroom()
    z = np.minimum(h, np.maximum(0, int(round(nxt + 1)) - env.wh_stocks))
    if jitter > 0:
        z = z + rng.integers(-2, 3, size=env.J)
    return x, env.project_feasible(x, z)


def _sq_action(env: SupplyChainEnv, rng, jitter=True):
    s = env.D
    Q = env.prod_max // 2
    if jitter:
        s = max(0, int(round(s * rng.uniform(0.7, 1.3))))
        Q = max(1, int(round(Q * rng.uniform(0.7, 1.3))))
    z = np.where(env.wh_stocks < s, Q, 0).astype(np.int64)
    x = int(np.clip(int(z.sum()) - env.factory_stock + s, 0, env.prod_max))
    return x, env.project_feasible(x, z)


def generate_dataset(params: dict, n_episodes: int = 5000,
                     master_seed: int = 20260819,
                     n_counterfactual: int = 0) -> pd.DataFrame:
    """Roll out the behavioural mixture and log one row per executed decision.

    COUNTERFACTUAL ACTION AUGMENTATION  (n_counterfactual > 0)
    ----------------------------------------------------------
    A controller that minimises a surrogate over candidate actions needs the
    surrogate to rank *different actions at the same state*.  One executed
    action per state gives the network almost no signal about that direction,
    which is why a model with validation R^2 = 0.98 can still rank candidates
    badly (Reviewer 1 comment 6, Reviewer 2).

    For every logged transition we therefore also log `n_counterfactual`
    alternative feasible actions evaluated against the SAME realised demand
    d(t), using the firm's own cost-accounting identity (Eq. 6).  This uses no
    information that is unavailable offline: the demand is already logged and
    the cost formula is the accounting model the firm operates.  Counterfactual
    rows carry is_counterfactual = 1 and advance no state; only the executed
    action drives the simulation.
    """
    env = SupplyChainEnv(params, seed=master_seed)
    J, tau = env.J, env.tau
    classes = [c for c, _ in BEHAVIOUR_MIX]
    probs = np.array([p for _, p in BEHAVIOUR_MIX])
    mix_rng = np.random.default_rng(master_seed + 1)
    act_rng = np.random.default_rng(master_seed + 2)
    rows = []

    for ep in range(n_episodes):
        cls = classes[int(mix_rng.choice(len(classes), p=probs))]
        env.reset(seed=master_seed + 1000000 + ep)
        for t in range(env.T):
            fs = int(env.factory_stock)
            ws = env.wh_stocks.copy()
            hist = np.stack(list(env.demand_history))          # (tau, J)

            if cls == "uniform":
                x = int(act_rng.integers(0, env.prod_max + 1))
                smp = FeasibleSampler(env.headroom(), env.availability(x))
                z = smp.sample(1, act_rng)[0]
            elif cls == "greedy":
                x, z = _greedy_action(env, act_rng)
            elif cls == "sq":
                x, z = _sq_action(env, act_rng)
            else:
                x, z = _greedy_action(env, act_rng, jitter=1.0)

            cf_actions = []
            if n_counterfactual > 0:
                for _ in range(n_counterfactual):
                    xc = int(act_rng.integers(0, env.prod_max + 1))
                    zc = FeasibleSampler(env.headroom(),
                                         env.availability(xc)).sample(1, act_rng)[0]
                    cf_actions.append((xc, zc))

            _, cost, done, info = env.step(x, z, strict=True)

            # counterfactual rows: same state, same realised demand, other action
            for (xc, zc) in cf_actions:
                cc = env.cost_of(xc, zc, info["demand"],
                                 factory_stock=fs, wh_stocks=ws)
                crow = dict(episode_id=ep, timestep=t,
                            setting=params["setting_name"], behaviour="counterfactual",
                            state_factory_stock=fs, action_production=xc, cost=cc,
                            is_counterfactual=1, done=int(done),
                            cost_production=np.nan, cost_var_logistic=np.nan,
                            cost_fixed_logistic=np.nan, cost_holding_factory=np.nan,
                            cost_holding_wh=np.nan, cost_backorder=np.nan,
                            vehicles=int(np.ceil(zc / env.vehicle_cap).sum()))
                for j in range(J):
                    crow[f"state_wh_stock_{j}"] = int(ws[j])
                    crow[f"action_shipment_{j}"] = int(zc[j])
                    crow[f"demand_wh{j}"] = int(info["demand"][j])
                    crow[f"next_wh_stock_{j}"] = np.nan
                for lag in range(1, tau + 1):
                    for j in range(J):
                        crow[f"state_demand_lag{lag}_wh{j}"] = int(hist[tau - lag, j])
                crow["next_factory_stock"] = np.nan
                rows.append(crow)

            row = dict(episode_id=ep, timestep=t, setting=params["setting_name"],
                       behaviour=cls, state_factory_stock=fs,
                       action_production=x, cost=cost, is_counterfactual=0,
                       cost_production=info["prod"],
                       cost_var_logistic=info["var_log"],
                       cost_fixed_logistic=info["fix_log"],
                       cost_holding_factory=info["hold_f"],
                       cost_holding_wh=info["hold_w"],
                       cost_backorder=info["back"],
                       vehicles=info["vehicles"], done=int(done))
            for j in range(J):
                row[f"state_wh_stock_{j}"] = int(ws[j])
                row[f"action_shipment_{j}"] = int(z[j])
                row[f"demand_wh{j}"] = int(info["demand"][j])
                row[f"next_wh_stock_{j}"] = int(env.wh_stocks[j])
            for lag in range(1, tau + 1):
                for j in range(J):
                    row[f"state_demand_lag{lag}_wh{j}"] = int(hist[tau - lag, j])
            row["next_factory_stock"] = int(env.factory_stock)
            rows.append(row)

    return pd.DataFrame(rows)


def add_cost_to_go(df: pd.DataFrame, K: int = 3, gamma: float = 0.9) -> pd.DataFrame:
    """Add the K-step discounted cost-to-go target  G_t = sum_{k<K} gamma^k c_{t+k}.

    Reviewer 1 comment 2 asks for a future-aware regression target.  We keep the
    horizon short (K steps, discounted) so that the target stays learnable while
    still charging a candidate action for the backorders it causes later.
    Steps within K of the episode end use the truncated sum (the episode ends,
    so there is no cost beyond T).
    """
    df = df.sort_values(["episode_id", "timestep",
                         "is_counterfactual"]).reset_index(drop=True)
    out = np.full(len(df), np.nan, dtype=np.float64)
    real = df[df["is_counterfactual"] == 0]
    for _, g in real.groupby("episode_id", sort=False):
        c = g["cost"].to_numpy()
        idx = g.index.to_numpy()
        n = len(c)
        acc = np.zeros(n)
        for k in range(K):
            acc[: n - k] += (gamma ** k) * c[k:]
        out[idx] = acc
    df[f"cost_to_go_K{K}"] = out
    return df
