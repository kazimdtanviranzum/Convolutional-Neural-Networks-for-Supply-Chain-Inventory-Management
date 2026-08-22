"""
Two mitigations for surrogate exploitation under controller-induced distribution
shift (Section 7.3 of the revision).

(M1)  CONSERVATIVE ENSEMBLE SCORING
      Train K surrogates from independent seeds and score a candidate by

          s(a) = mean_k ĉ_k(a) + kappa * sd_k ĉ_k(a)

      Candidates about which the ensemble disagrees are penalised, so the
      argmin is pushed away from actions whose cost is uncertain — which,
      empirically, are exactly the actions whose cost is under-predicted.
      kappa = 0 recovers plain ensemble averaging; kappa -> inf recovers the
      most conservative candidate.  This is the standard pessimism device from
      offline reinforcement learning, applied to a cost surrogate.

(M2)  ON-POLICY (DAgger-STYLE) DATA COLLECTION
      The surrogate is trained on behavioural states but queried on states the
      controller itself induces.  Round r collects episodes *under the current
      controller* (with epsilon-greedy exploration so the data is not degenerate),
      logs the executed action plus counterfactual alternatives against the same
      realised demand, appends to the training set, and retrains.  This closes
      the distribution-shift loop directly, at the cost of the purely-offline
      property that motivates the method — which is why it is reported as a
      separate variant rather than folded into the main method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .env import FeasibleSampler, SupplyChainEnv


# --------------------------------------------------------------------------- #
#  (M1) Conservative ensemble surrogate                                        #
# --------------------------------------------------------------------------- #

class EnsembleSurrogate:
    """Duck-typed drop-in for `Surrogate` with an uncertainty penalty."""

    def __init__(self, members, kappa=0.0):
        assert len(members) >= 1
        self.members = list(members)
        self.kappa = float(kappa)
        m0 = self.members[0]
        self.params, self.target = m0.params, m0.target
        self.J, self.tau = m0.J, m0.tau
        self.history = dict(
            ensemble_size=len(self.members), kappa=self.kappa,
            member_val_r2=[m.history["best_val_r2"] for m in self.members],
            best_val_r2=float(np.mean([m.history["best_val_r2"]
                                       for m in self.members])))

    def score(self, demand_hist, dense_raw):
        preds = np.stack([m.score(demand_hist, dense_raw) for m in self.members])
        mu = preds.mean(axis=0)
        if self.kappa == 0.0 or len(self.members) == 1:
            return mu
        sd = preds.std(axis=0, ddof=1) if len(self.members) > 1 else 0.0
        return mu + self.kappa * sd

    def score_with_spread(self, demand_hist, dense_raw):
        preds = np.stack([m.score(demand_hist, dense_raw) for m in self.members])
        return preds.mean(axis=0), preds.std(axis=0, ddof=1)


# --------------------------------------------------------------------------- #
#  (M2) On-policy data collection                                              #
# --------------------------------------------------------------------------- #

def collect_on_policy(params: dict, controller, n_episodes: int,
                      n_counterfactual: int = 4, epsilon: float = 0.15,
                      seed: int = 7_000_000, episode_id_offset: int = 10_000_000,
                      K: int = 3, gamma: float = 0.9) -> pd.DataFrame:
    """Roll the current controller and log its own state distribution.

    With probability `epsilon` the executed shipment is replaced by a uniform
    draw from the feasible set, so the appended data retains action coverage
    around the controller's trajectory rather than collapsing onto it.
    """
    env = SupplyChainEnv(params, seed=seed)
    J, tau = env.J, env.tau
    rng = np.random.default_rng(seed + 1)
    rows = []

    for ep in range(n_episodes):
        obs = env.reset(seed=seed + 1_000 + ep)
        done = False
        while not done:
            fs = int(env.factory_stock)
            ws = env.wh_stocks.copy()
            hist = np.stack(list(env.demand_history))          # (tau, J)

            x, z = controller.act(obs, env)
            if rng.random() < epsilon:
                z = FeasibleSampler(env.headroom(),
                                    env.availability(x)).sample(1, rng)[0]

            cf = []
            for _ in range(n_counterfactual):
                xc = int(rng.integers(0, env.prod_max + 1))
                zc = FeasibleSampler(env.headroom(),
                                     env.availability(xc)).sample(1, rng)[0]
                cf.append((xc, zc))

            obs, cost, done, info = env.step(x, z, strict=True)

            def _row(xx, zz, cc, is_cf):
                r = dict(episode_id=episode_id_offset + ep,
                         timestep=int(env.t - 1), setting=params["setting_name"],
                         behaviour="on_policy_cf" if is_cf else "on_policy",
                         state_factory_stock=fs, action_production=int(xx),
                         cost=float(cc), is_counterfactual=int(is_cf),
                         done=int(done), vehicles=int(np.ceil(
                             np.asarray(zz) / env.vehicle_cap).sum()),
                         cost_production=np.nan, cost_var_logistic=np.nan,
                         cost_fixed_logistic=np.nan, cost_holding_factory=np.nan,
                         cost_holding_wh=np.nan, cost_backorder=np.nan,
                         next_factory_stock=np.nan)
                for j in range(J):
                    r[f"state_wh_stock_{j}"] = int(ws[j])
                    r[f"action_shipment_{j}"] = int(zz[j])
                    r[f"demand_wh{j}"] = int(info["demand"][j])
                    r[f"next_wh_stock_{j}"] = np.nan
                for lag in range(1, tau + 1):
                    for jj in range(J):
                        r[f"state_demand_lag{lag}_wh{jj}"] = int(hist[tau - lag, jj])
                return r

            for (xc, zc) in cf:
                cc = env.cost_of(xc, zc, info["demand"],
                                 factory_stock=fs, wh_stocks=ws)
                rows.append(_row(xc, zc, cc, True))
            rows.append(_row(x, z, cost, False))

    df = pd.DataFrame(rows)
    # cost-to-go along the executed trajectory only
    df = df.sort_values(["episode_id", "timestep", "is_counterfactual"]
                        ).reset_index(drop=True)
    out = np.full(len(df), np.nan)
    real = df[df["is_counterfactual"] == 0]
    for _, g in real.groupby("episode_id", sort=False):
        c = g["cost"].to_numpy()
        idx = g.index.to_numpy()
        acc = np.zeros(len(c))
        for k in range(K):
            acc[: len(c) - k] += (gamma ** k) * c[k:]
        out[idx] = acc
    df[f"cost_to_go_K{K}"] = out
    return df
