"""
Two-echelon divergent supply-chain inventory management (SCIM) environment.

Reference formulation: Stranieri, Fadda & Stella (2024), IJPE 268, 109099.

This module makes the *event timeline* and the *feasible action set* explicit,
addressing Reviewer 1 comments 1, 4 and 9 of the ARRAY-D-26-03790 review.

EVENT TIMELINE WITHIN PERIOD t  (strict order)
-----------------------------------------------
  (T1) Controller observes s(t) = (I_F(t), I_1(t)..I_J(t),
                                   d(t-1)..d(t-tau), t).
       The realisation d(t) is NOT yet drawn and is NOT observable.
  (T2) Production x(t) is chosen, 0 <= x(t) <= X_max, integer.
  (T3) Production arrives immediately:
           I_F^+ = min(I_F(t) + x(t), X_cap)
       => newly produced units ARE available for shipment in the same period.
  (T4) Shipments z(t) are chosen from the feasible set A(s(t), x(t)) below.
  (T5) Shipments leave the factory:  I_F(t+1) = I_F^+ - sum_j z_j(t)
  (T6) Demand d(t) is drawn from the seasonal process and realised.
  (T7) I_j(t+1) = min(I_j(t) + z_j(t), C_j) - d_j(t)      (negative = backorder)
  (T8) Cost C(t) is computed and returned.

Because d(t) is drawn at (T6) and the action is fixed at (T4), no current or
future demand information can leak into the controller.  The column
`demand_wh{j}` stored in the offline dataset is used ONLY to compute the
regression target at (T8); it is never an input feature.

FEASIBLE ACTION SET  A(s, x)
-----------------------------
  A = min(I_F + x, X_cap)                       (post-production availability)
  h_j = min(C_j, max(0, C_j - I_j))             (warehouse head-room)
  A(s,x) = { z in Z_+^J : z_j <= h_j  for all j,
                          sum_j z_j <= A,                <-- AGGREGATE constraint
                          y_j = ceil(z_j / V),
                          sum_j y_j <= Y_max }           (fleet cap; +inf by default)

The aggregate constraint sum_j z_j <= A was *missing* from Eq. (3) of the
original submission.  It is now enforced constructively: every candidate that
any policy proposes is drawn from, or projected onto, A(s,x), so no policy can
ever dispatch more than the factory holds.
"""

from __future__ import annotations

import collections
import math

import numpy as np

# --------------------------------------------------------------------------- #
#  Environment parameter presets                                              #
# --------------------------------------------------------------------------- #

_COMMON = dict(prod_cost=1.0, backorder_cost=10.0, fleet_cap=None)

SMALL_BERNOULLI = dict(
    setting_name="small_bernoulli", J=2, T=7, D=5, P=5, phi=0,
    noise_type="bernoulli", prod_max=15, factory_cap=20, wh_cap=10,
    factory_storage_cost=0.1, wh_storage_cost=1.0, vehicle_cap=3,
    fixed_logistic_cost=0.7, var_logistic_cost=0.03, demand_history_len=2,
    **_COMMON)

SMALL_CUSTOM = dict(
    setting_name="small_custom", J=2, T=7, D=5, P=5, phi=0,
    noise_type="custom", prod_max=15, factory_cap=20, wh_cap=10,
    factory_storage_cost=0.1, wh_storage_cost=1.0, vehicle_cap=3,
    fixed_logistic_cost=0.7, var_logistic_cost=0.03, demand_history_len=2,
    **_COMMON)

LARGE_5W = dict(
    setting_name="large_5w", J=5, T=12, D=2, P=6, phi=0,
    noise_type="negbinomial", prod_max=13, factory_cap=18, wh_cap=6,
    factory_storage_cost=0.05, wh_storage_cost=1.5, vehicle_cap=2,
    fixed_logistic_cost=0.85, var_logistic_cost=0.04, demand_history_len=3,
    **_COMMON)

LARGE_10W = dict(
    setting_name="large_10w", J=10, T=12, D=2, P=6, phi=0,
    noise_type="negbinomial", prod_max=25, factory_cap=30, wh_cap=6,
    factory_storage_cost=0.05, wh_storage_cost=1.5, vehicle_cap=2,
    fixed_logistic_cost=0.85, var_logistic_cost=0.04, demand_history_len=3,
    **_COMMON)

# extra generalisation settings requested by Reviewer 2
LONG_HORIZON = dict(
    setting_name="long_horizon_24", J=3, T=24, D=4, P=8, phi=0,
    noise_type="poisson", prod_max=18, factory_cap=24, wh_cap=8,
    factory_storage_cost=0.08, wh_storage_cost=1.2, vehicle_cap=3,
    fixed_logistic_cost=0.75, var_logistic_cost=0.035, demand_history_len=4,
    **_COMMON)

HIGH_BACKORDER = dict(
    setting_name="high_backorder", J=3, T=12, D=3, P=6, phi=0,
    noise_type="negbinomial", prod_max=15, factory_cap=20, wh_cap=8,
    factory_storage_cost=0.05, wh_storage_cost=0.8, vehicle_cap=2,
    fixed_logistic_cost=0.85, var_logistic_cost=0.04, demand_history_len=3,
    prod_cost=1.0, backorder_cost=25.0, fleet_cap=None)

ALL_SETTINGS = {p["setting_name"]: p for p in
                [SMALL_BERNOULLI, SMALL_CUSTOM, LARGE_5W, LARGE_10W,
                 LONG_HORIZON, HIGH_BACKORDER]}


# --------------------------------------------------------------------------- #
#  Simulator                                                                  #
# --------------------------------------------------------------------------- #

class SupplyChainEnv:
    """Two-echelon divergent SCIM simulator (single product, J warehouses)."""

    def __init__(self, params: dict, seed: int = 42):
        p = params
        self.params = p
        self.J = p["J"]
        self.T = p["T"]
        self.D = p["D"]
        self.P = p["P"]
        self.phi = p["phi"]
        self.noise_type = p["noise_type"]
        self.prod_max = p["prod_max"]
        self.factory_cap = p["factory_cap"]
        self.wh_cap = p["wh_cap"]
        self.prod_cost = p["prod_cost"]
        self.factory_sc = p["factory_storage_cost"]
        self.wh_sc = p["wh_storage_cost"]
        self.vehicle_cap = p["vehicle_cap"]
        self.fixed_logistic = p["fixed_logistic_cost"]
        self.var_logistic = p["var_logistic_cost"]
        self.backorder_cost = p["backorder_cost"]
        self.fleet_cap = p.get("fleet_cap")
        self.tau = p["demand_history_len"]
        self._rng = np.random.default_rng(seed)
        self.reset()

    # ---------------- demand process ---------------- #

    def seasonal_base(self, t: int) -> int:
        """floor( D * (1 + sin(2 pi (t - phi) / P)) )  -- Eq. (15) of the paper."""
        return int(math.floor(self.D * (1.0 + math.sin(2.0 * math.pi *
                                                       (t - self.phi) / self.P))))

    def _noise(self, rng=None) -> int:
        r = rng if rng is not None else self._rng
        nt = self.noise_type
        if nt == "bernoulli":
            return int(r.choice([0, 1]))
        if nt == "custom":
            return int(r.choice([0, 5]))
        if nt == "negbinomial":
            return int(r.negative_binomial(3, 0.7))
        if nt == "poisson":
            return int(r.poisson(1.5))
        return 0

    def generate_demand(self, t: int, rng=None) -> np.ndarray:
        base = self.seasonal_base(t)
        return np.array([max(0, base + self._noise(rng)) for _ in range(self.J)],
                        dtype=np.int64)

    # ---------------- state ---------------- #

    def reset(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.factory_stock = 0
        self.wh_stocks = np.zeros(self.J, dtype=np.int64)
        self.t = 0
        self.demand_history = collections.deque(
            [np.zeros(self.J, dtype=np.int64)] * self.tau, maxlen=self.tau)
        return self._obs()

    def _obs(self) -> np.ndarray:
        stocks = np.concatenate([[self.factory_stock], self.wh_stocks])
        hist = np.concatenate(list(self.demand_history))
        return np.concatenate([stocks, hist, [self.t]]).astype(np.float32)

    def snapshot(self) -> dict:
        return dict(factory_stock=int(self.factory_stock),
                    wh_stocks=self.wh_stocks.copy(),
                    t=int(self.t),
                    demand_history=[h.copy() for h in self.demand_history],
                    rng_state=self._rng.bit_generator.state)

    def restore(self, snap: dict):
        self.factory_stock = snap["factory_stock"]
        self.wh_stocks = snap["wh_stocks"].copy()
        self.t = snap["t"]
        self.demand_history = collections.deque(
            [h.copy() for h in snap["demand_history"]], maxlen=self.tau)
        self._rng.bit_generator.state = snap["rng_state"]

    # ---------------- feasibility ---------------- #

    def availability(self, x: int) -> int:
        """A = min(I_F + x, X_cap): units at the factory after (T3), before (T5)."""
        return int(min(self.factory_stock + int(x), self.factory_cap))

    def headroom(self) -> np.ndarray:
        """h_j = min(C_j, max(0, C_j - I_j)) : max useful units shippable to j."""
        return np.minimum(self.wh_cap,
                          np.maximum(0, self.wh_cap - self.wh_stocks)).astype(np.int64)

    def is_feasible(self, x: int, z: np.ndarray) -> bool:
        z = np.asarray(z, dtype=np.int64)
        if not (0 <= int(x) <= self.prod_max):
            return False
        if np.any(z < 0) or np.any(z > self.headroom()):
            return False
        if int(z.sum()) > self.availability(x):
            return False
        if self.fleet_cap is not None:
            y = np.ceil(z / self.vehicle_cap).astype(np.int64)
            if int(y.sum()) > self.fleet_cap:
                return False
        return True

    def project_feasible(self, x: int, z) -> np.ndarray:
        """Largest-remainder projection of an arbitrary z onto A(s,x)."""
        z = np.maximum(0, np.round(np.asarray(z, dtype=float))).astype(np.int64)
        z = np.minimum(z, self.headroom())
        A = self.availability(x)
        tot = int(z.sum())
        if tot > A and tot > 0:
            scaled = z * (A / tot)
            base = np.floor(scaled).astype(np.int64)
            rem = A - int(base.sum())
            if rem > 0:
                order = np.argsort(-(scaled - base))
                base[order[:rem]] += 1
            z = base
        return z

    # ---------------- transition ---------------- #

    def step(self, x, z, strict: bool = True):
        """Advance one period.  `strict=True` asserts the action is feasible."""
        assert self.t < self.T, "episode already finished"
        x = int(np.clip(int(round(float(x))), 0, self.prod_max))
        z = np.asarray(z, dtype=np.int64)
        if strict:
            assert self.is_feasible(x, z), (
                f"infeasible action x={x} z={z} "
                f"(A={self.availability(x)}, h={self.headroom()})")
        else:
            z = self.project_feasible(x, z)

        # (T3) production arrives
        self.factory_stock = self.availability(x)
        # (T5) shipments leave
        self.factory_stock -= int(z.sum())
        # (T6) demand realises
        demands = self.generate_demand(self.t)
        # (T7) warehouse balance
        new_wh = np.minimum(self.wh_stocks + z, self.wh_cap) - demands

        # (T8) cost
        y = np.ceil(z / self.vehicle_cap).astype(np.int64)
        c_prod = self.prod_cost * x
        c_var = self.var_logistic * float(z.sum())
        c_fixed = self.fixed_logistic * float(y.sum())
        c_hf = self.factory_sc * max(self.factory_stock, 0)
        c_hw = self.wh_sc * float(np.maximum(new_wh, 0).sum())
        c_bo = self.backorder_cost * float(np.abs(np.minimum(new_wh, 0)).sum())
        total = c_prod + c_var + c_fixed + c_hf + c_hw + c_bo

        self.wh_stocks = new_wh
        self.demand_history.append(demands.copy())
        self.t += 1
        info = dict(prod=c_prod, var_log=c_var, fix_log=c_fixed,
                    hold_f=c_hf, hold_w=c_hw, back=c_bo, demand=demands,
                    vehicles=int(y.sum()))
        return self._obs(), total, (self.t == self.T), info

    def cost_of(self, x: int, z: np.ndarray, demands: np.ndarray,
                factory_stock=None, wh_stocks=None) -> float:
        """Deterministic one-step cost for a *given* demand realisation.

        Used for the exact-best-action / regret analysis (Reviewer 1 comment 6).
        Does not mutate the environment.
        """
        fs = self.factory_stock if factory_stock is None else factory_stock
        ws = self.wh_stocks if wh_stocks is None else wh_stocks
        x = int(x)
        z = np.asarray(z, dtype=np.int64)
        fs_after = min(fs + x, self.factory_cap) - int(z.sum())
        new_wh = np.minimum(ws + z, self.wh_cap) - demands
        y = np.ceil(z / self.vehicle_cap).astype(np.int64)
        return float(self.prod_cost * x
                     + self.var_logistic * float(z.sum())
                     + self.fixed_logistic * float(y.sum())
                     + self.factory_sc * max(fs_after, 0)
                     + self.wh_sc * float(np.maximum(new_wh, 0).sum())
                     + self.backorder_cost * float(np.abs(np.minimum(new_wh, 0)).sum()))

    @property
    def obs_dim(self):
        return (1 + self.J) + self.tau * self.J + 1


# --------------------------------------------------------------------------- #
#  Exact uniform sampling over the feasible shipment set                      #
# --------------------------------------------------------------------------- #

class FeasibleSampler:
    """Exact uniform sampler over  { z in Z_+^J : z_j<=h_j, sum z_j <= A }.

    Reviewer 1 comment 9 asks precisely how "uniform sampling over a
    constrained, discrete, multi-warehouse action space" is defined.  We define
    it as the *uniform distribution over the integer lattice points of the
    feasible polytope* and sample from it exactly, using a backward dynamic
    program that counts completions.

        N_j(a) = number of ways to choose (z_j..z_{J-1}) with
                 sum <= a and z_k <= h_k
        N_J(a) = 1

    Then z_j is drawn with probability  N_{j+1}(a - v) / N_j(a)  for
    v = 0..min(h_j, a).  This is exact (no rejection, no bias) and is
    O(J * A) per sample after an O(J * A * max_h) table build.

    Duplicates are possible by construction (the lattice is finite); they are
    removed before scoring so the effective candidate pool is a set.
    """

    def __init__(self, headroom: np.ndarray, A: int):
        self.h = np.asarray(headroom, dtype=np.int64)
        self.A = int(max(0, A))
        self.J = len(self.h)
        A1 = self.A + 1
        # counts[j][a] = number of feasible completions from index j with budget a
        counts = np.zeros((self.J + 1, A1), dtype=np.float64)
        counts[self.J, :] = 1.0
        for j in range(self.J - 1, -1, -1):
            hj = int(self.h[j])
            for a in range(A1):
                counts[j, a] = counts[j + 1, max(0, a - min(hj, a)): a + 1].sum()
        self.counts = counts
        # per-column normalised cumulative tables:  cum[j][a, v]
        self.cum = []
        for j in range(self.J):
            hj = int(self.h[j])
            W = np.zeros((A1, hj + 1))
            for v in range(min(hj, self.A) + 1):
                W[v:, v] = counts[j + 1, : A1 - v]
            s = W.sum(axis=1, keepdims=True)
            s[s == 0] = 1.0
            self.cum.append(np.cumsum(W / s, axis=1))

    def size(self) -> int:
        return float(self.counts[0, self.A])

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Vectorised exact uniform draw of n lattice points."""
        out = np.zeros((n, self.J), dtype=np.int64)
        a = np.full(n, self.A, dtype=np.int64)
        for j in range(self.J):
            cum = self.cum[j]
            u = rng.random(n)
            rows = cum[a]                                   # (n, h_j+1)
            v = (rows < u[:, None]).sum(axis=1)
            v = np.minimum(v, np.minimum(self.h[j], a))
            out[:, j] = v
            a -= v
        return out

    def enumerate_all(self, cap: int = 200000):
        """Full enumeration of the feasible set (small settings only)."""
        if self.size() > cap:
            return None
        res = []

        def rec(j, a, acc):
            if j == self.J:
                res.append(list(acc))
                return
            for v in range(0, min(int(self.h[j]), a) + 1):
                acc.append(v)
                rec(j + 1, a - v, acc)
                acc.pop()

        rec(0, self.A, [])
        return np.array(res, dtype=np.int64)


def canonical_candidates(env: SupplyChainEnv, x: int) -> np.ndarray:
    """Structured candidates always injected into the pool.

    Reviewer 1 comment 9 asks whether "important candidates such as zero
    shipment, capacity-filling actions, or heuristic solutions are always
    included".  From the revised version onwards, they are.
    """
    h = env.headroom()
    A = env.availability(x)
    J = env.J
    cands = [np.zeros(J, dtype=np.int64)]                       # ship nothing

    # (a) greedy fill-to-headroom, largest-need first, respecting A
    z = np.zeros(J, dtype=np.int64)
    budget = A
    for j in np.argsort(-h):
        take = int(min(h[j], budget))
        z[j] = take
        budget -= take
    cands.append(z)

    # (b) equal split of the budget
    if J > 0:
        per = A // J
        cands.append(np.minimum(h, per))

    # (c) cover the expected next-period demand at every warehouse
    nxt = env.seasonal_base(env.t)
    need = np.minimum(h, np.maximum(0, nxt - env.wh_stocks))
    cands.append(env.project_feasible(x, need))

    # (d) base-stock action: fill to capacity where inventory is below reorder point
    trig = env.wh_stocks < env.D
    bs = np.where(trig, h, 0)
    cands.append(env.project_feasible(x, bs))

    out = np.unique(np.stack(cands), axis=0)
    return out
