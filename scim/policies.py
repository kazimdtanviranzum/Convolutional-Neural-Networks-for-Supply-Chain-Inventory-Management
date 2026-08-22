"""
All controllers compared in the study.

  RandomFeasible        uniform over A(s,x)                       (lower bound)
  StaticSQ              (s,Q) with the FIXED parameters of the original
                        submission: s = D, Q = floor(X_max/2)
  TunedSQ               (s,Q) with parameters tuned by differential evolution
                        on a training seed block, evaluated on a disjoint block
  BaseStock             (s,S) fill-to-S policy, S tuned jointly with s
  DataDrivenSQ          time-varying reorder points calibrated from the offline
                        dataset (kept for continuity with the original tables)
  SeasonalHeuristic     production-only seasonal rule, equal-split shipping
  PPOProduction         PPO agent for the production scalar (shared checkpoint)
  DRLBD                 PPOProduction + two-stage stochastic MILP shipping
  CNNSSC                PPOProduction + one-step surrogate + sampled search
                        (= the method of the original submission, now named
                        honestly as a one-step surrogate sampling controller)
  CNNMPC                PPOProduction + genuine receding-horizon MPC:
                        H-step rollout under a fitted demand model, discounted
                        stage costs from the surrogate, learned terminal
                        cost-to-go, re-solved every period
"""

from __future__ import annotations

import time

import numpy as np

from .env import FeasibleSampler, SupplyChainEnv, canonical_candidates


# ===========================================================================
#  Classical policies
# ===========================================================================

class RandomFeasible:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        x = int(self.rng.integers(0, env.prod_max + 1))
        smp = FeasibleSampler(env.headroom(), env.availability(x))
        return x, smp.sample(1, self.rng)[0]


class StaticSQ:
    """(s,Q) with the fixed parameters used to produce Table 4 of the original
    submission:  s = D (demand amplitude),  Q = floor(X_max / 2).
    No tuning of any kind is applied; this resolves the inconsistency flagged in
    Reviewer 1 comment 5 by naming the variant explicitly."""
    name = "Static sQ (fixed)"

    def act(self, obs, env):
        s, Q = env.D, env.prod_max // 2
        z = np.where(env.wh_stocks < s, Q, 0).astype(np.int64)
        x = int(np.clip(int(z.sum()) - env.factory_stock + s, 0, env.prod_max))
        return x, env.project_feasible(x, z)


class ParamSQ:
    """(s,Q) with free parameters; trigger and quantity fully decoupled."""

    def __init__(self, s, Q, x_target, name="Tuned sQ"):
        self.s, self.Q, self.x_target, self.name = float(s), float(Q), float(x_target), name

    def act(self, obs, env):
        z = np.where(env.wh_stocks < self.s, int(round(self.Q)), 0).astype(np.int64)
        x = int(np.clip(int(z.sum()) - env.factory_stock + int(round(self.x_target)),
                        0, env.prod_max))
        return x, env.project_feasible(x, z)


class BaseStock:
    """(s,S) base-stock: when I_j < s, fill warehouse j up to S."""

    def __init__(self, s, S, x_target, name="Base-stock (s,S)"):
        self.s, self.S, self.x_target, self.name = float(s), float(S), float(x_target), name

    def act(self, obs, env):
        need = np.maximum(0, int(round(self.S)) - env.wh_stocks)
        z = np.where(env.wh_stocks < self.s, need, 0).astype(np.int64)
        x = int(np.clip(int(z.sum()) - env.factory_stock + int(round(self.x_target)),
                        0, env.prod_max))
        return x, env.project_feasible(x, z)


class DataDrivenSQ:
    """Time-varying reorder points calibrated from the offline dataset."""
    name = "DataDrivenSQ"

    def __init__(self, df, params, z_score=0.0):
        J, T = params["J"], params["T"]
        self.s_t = np.zeros((T, J))
        for t in range(T):
            g = df[df["timestep"] == t]
            for j in range(J):
                col = f"demand_wh{j}"
                if col in g and len(g):
                    self.s_t[t, j] = g[col].mean() + z_score * g[col].std()
        self.Q = params["wh_cap"]

    def act(self, obs, env):
        s = self.s_t[min(env.t, len(self.s_t) - 1)]
        z = np.where(env.wh_stocks < s, self.Q, 0).astype(np.int64)
        x = int(np.clip(int(z.sum()) - env.factory_stock + int(s.mean()),
                        0, env.prod_max))
        return x, env.project_feasible(x, z)


class SeasonalHeuristic:
    """Production-only seasonal rule with equal-split shipping.

    NOTE: in the original submission this policy was labelled 'PPO surrogate'.
    It contains no learned component.  It is renamed here (Reviewer 1 comment 5)
    and a genuinely trained PPO agent is reported separately."""
    name = "Seasonal heuristic"

    def act(self, obs, env):
        nxt = np.mean([env.seasonal_base(env.t + k) for k in (1, 2)])
        x = int(np.clip(round(max(0.0, 1.2 * nxt * env.J - env.factory_stock)),
                        0, env.prod_max))
        A = env.availability(x)
        per = A // env.J if env.J else 0
        z = np.minimum(env.headroom(), per)
        return x, env.project_feasible(x, z)


# ===========================================================================
#  PPO production agent  (shared by DRLBD, CNN-SSC and CNN-MPC)
# ===========================================================================

import torch
torch.set_num_threads(1)
import torch.nn as nn


class PPOProduction:
    """Compact discrete PPO over the production action x in {0..X_max}.

    Trained with a fixed cheap shipping rule in the loop (greedy fill), then
    frozen.  The identical frozen checkpoint is used by DRLBD, CNN-SSC and
    CNN-MPC, so any difference between those three methods is attributable to
    the shipping module alone.
    """
    name = "PPO production"

    def __init__(self, params, hidden=64, seed=42):
        torch.manual_seed(seed)
        self.params = params
        obs_dim = (1 + params["J"]) + params["demand_history_len"] * params["J"] + 1
        self.n_act = params["prod_max"] + 1
        self.pi = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                nn.Linear(hidden, hidden), nn.Tanh(),
                                nn.Linear(hidden, self.n_act))
        self.v = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                               nn.Linear(hidden, hidden), nn.Tanh(),
                               nn.Linear(hidden, 1))
        self.obs_mu = None
        self.obs_sd = None
        self.config = dict(hidden=hidden, seed=seed)

    # ------- shipping rule used only while PPO is being trained ------- #
    @staticmethod
    def _train_ship(env, x):
        h = env.headroom()
        A = env.availability(x)
        z = np.zeros(env.J, dtype=np.int64)
        budget = A
        for j in np.argsort(-h):
            take = int(min(h[j], budget))
            z[j] = take
            budget -= take
        return z

    def _norm(self, o):
        if self.obs_mu is None:
            return o
        return (o - self.obs_mu) / self.obs_sd

    def train(self, n_iters=120, n_epi=16, lr=3e-4, gamma=0.99, lam=0.95,
              clip=0.2, epochs=6, ent_coef=0.005, seed=42, verbose=False):
        p = self.params
        env = SupplyChainEnv(p, seed=seed)
        opt = torch.optim.Adam(list(self.pi.parameters()) + list(self.v.parameters()), lr=lr)
        rng = np.random.default_rng(seed)
        # observation normalisation from a random rollout
        warm = []
        for e in range(30):
            o = env.reset(seed=seed + e)
            for _ in range(p["T"]):
                warm.append(o)
                xx = int(rng.integers(0, p["prod_max"] + 1))
                o, _, d, _ = env.step(xx, self._train_ship(env, xx))
                if d:
                    break
        warm = np.array(warm)
        self.obs_mu = warm.mean(0)
        self.obs_sd = warm.std(0) + 1e-6
        cost_scale = 1.0
        history = []

        for it in range(n_iters):
            O, A_, LP, RET, ADV = [], [], [], [], []
            ep_costs = []
            for e in range(n_epi):
                o = env.reset(seed=int(rng.integers(0, 2 ** 31 - 1)))
                obs_l, act_l, lp_l, rew_l, val_l = [], [], [], [], []
                done = False
                while not done:
                    ot = torch.as_tensor(self._norm(o), dtype=torch.float32)
                    logits = self.pi(ot)
                    dist = torch.distributions.Categorical(logits=logits)
                    a = dist.sample()
                    val = self.v(ot).squeeze(-1).detach()
                    x = int(a.item())
                    o2, c, done, _ = env.step(x, self._train_ship(env, x))
                    obs_l.append(self._norm(o))
                    act_l.append(x)
                    lp_l.append(float(dist.log_prob(a).detach()))
                    rew_l.append(-c / cost_scale)
                    val_l.append(float(val))
                    o = o2
                ep_costs.append(-sum(rew_l) * cost_scale)
                # GAE
                val_l.append(0.0)
                adv, gae = np.zeros(len(rew_l)), 0.0
                for i in reversed(range(len(rew_l))):
                    delta = rew_l[i] + gamma * val_l[i + 1] - val_l[i]
                    gae = delta + gamma * lam * gae
                    adv[i] = gae
                ret = adv + np.array(val_l[:-1])
                O += obs_l; A_ += act_l; LP += lp_l
                RET += ret.tolist(); ADV += adv.tolist()

            if it == 0:
                cost_scale = max(1.0, float(np.mean(ep_costs)) / p["T"])
            Ot = torch.as_tensor(np.array(O), dtype=torch.float32)
            At = torch.as_tensor(np.array(A_), dtype=torch.long)
            LPt = torch.as_tensor(np.array(LP), dtype=torch.float32)
            RETt = torch.as_tensor(np.array(RET), dtype=torch.float32)
            ADVt = torch.as_tensor(np.array(ADV), dtype=torch.float32)
            ADVt = (ADVt - ADVt.mean()) / (ADVt.std() + 1e-8)

            for _ in range(epochs):
                logits = self.pi(Ot)
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(At)
                ratio = torch.exp(lp - LPt)
                l1 = ratio * ADVt
                l2 = torch.clamp(ratio, 1 - clip, 1 + clip) * ADVt
                pl = -torch.min(l1, l2).mean() - ent_coef * dist.entropy().mean()
                vl = ((self.v(Ot).squeeze(-1) - RETt) ** 2).mean()
                opt.zero_grad()
                (pl + 0.5 * vl).backward()
                nn.utils.clip_grad_norm_(list(self.pi.parameters())
                                         + list(self.v.parameters()), 0.5)
                opt.step()
            history.append(float(np.mean(ep_costs)))
            if verbose and (it + 1) % 20 == 0:
                print(f"      PPO iter {it+1:3d}/{n_iters}  "
                      f"mean episode cost = {np.mean(ep_costs):.1f}")
        self.history = history
        self.pi.eval(); self.v.eval()
        return history

    @torch.no_grad()
    def production(self, obs) -> int:
        ot = torch.as_tensor(self._norm(obs), dtype=torch.float32)
        return int(torch.argmax(self.pi(ot)).item())

    def act(self, obs, env):
        x = self.production(obs)
        return x, self._train_ship(env, x)


# ===========================================================================
#  DRLBD : PPO production + two-stage stochastic MILP shipping
# ===========================================================================

class DRLBD:
    """Two-stage stochastic MILP shipping module with integer vehicle variables.

    Reviewer 1 comment 5 asks for full documentation.  Recorded here and written
    to the results package: scenario count S, solver, time limit, MIP gap
    tolerance, achieved gap, model-construction time and solve time.

      first stage  : z_j integer in [0, h_j], sum_j z_j <= A,
                     y_j integer >= z_j / V                    (vehicles)
      second stage : for each of S sampled demand vectors, warehouse balance
                     with holding and backorder recourse
      objective    : variable + fixed logistics + (1/S) sum_s recourse cost
    """
    name = "DRLBD"

    def __init__(self, ppo: PPOProduction, params, n_scenarios=10,
                 time_limit=2.0, gap_rel=1e-4, seed=0):
        self.ppo, self.params = ppo, params
        self.S = n_scenarios
        self.time_limit = time_limit
        self.gap_rel = gap_rel
        self.rng = np.random.default_rng(seed)
        self.stats = dict(build_ms=[], solve_ms=[], status=[], gap=[],
                          ppo_ms=[], n_int_vars=[])
        import pulp
        self.pulp = pulp
        self.solver_name = f"CBC (PuLP {pulp.__version__})"

    def _scenarios(self, env):
        r = np.random.default_rng(int(self.rng.integers(0, 2 ** 31 - 1)))
        return np.array([env.generate_demand(env.t, rng=r) for _ in range(self.S)])

    def act(self, obs, env):
        pulp = self.pulp
        t0 = time.perf_counter()
        x = self.ppo.production(obs)
        self.stats["ppo_ms"].append((time.perf_counter() - t0) * 1e3)

        tb = time.perf_counter()
        p = self.params
        J = env.J
        A = env.availability(x)
        h = env.headroom()
        dem = self._scenarios(env)
        S = len(dem)

        prob = pulp.LpProblem("drlbd_ship", pulp.LpMinimize)
        z = [pulp.LpVariable(f"z{j}", 0, int(h[j]), cat="Integer") for j in range(J)]
        y = [pulp.LpVariable(f"y{j}", 0, None, cat="Integer") for j in range(J)]
        st = [[pulp.LpVariable(f"st{s}_{j}", 0) for j in range(J)] for s in range(S)]
        bo = [[pulp.LpVariable(f"bo{s}_{j}", 0) for j in range(J)] for s in range(S)]

        prob += (pulp.lpSum(p["var_logistic_cost"] * z[j] for j in range(J))
                 + pulp.lpSum(p["fixed_logistic_cost"] * y[j] for j in range(J))
                 + (1.0 / S) * pulp.lpSum(p["wh_storage_cost"] * st[s][j]
                                          + p["backorder_cost"] * bo[s][j]
                                          for s in range(S) for j in range(J)))
        prob += pulp.lpSum(z) <= A                       # aggregate availability
        for j in range(J):
            prob += p["vehicle_cap"] * y[j] >= z[j]
            for s in range(S):
                inv = int(env.wh_stocks[j]) + z[j] - int(dem[s, j])
                prob += st[s][j] >= inv
                prob += bo[s][j] >= -inv
        if p.get("fleet_cap"):
            prob += pulp.lpSum(y) <= p["fleet_cap"]
        build_ms = (time.perf_counter() - tb) * 1e3

        ts = time.perf_counter()
        status = prob.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=self.time_limit,
                                              gapRel=self.gap_rel))
        solve_ms = (time.perf_counter() - ts) * 1e3

        if pulp.LpStatus[status] in ("Optimal", "Feasible"):
            zv = np.array([int(round(pulp.value(v) or 0)) for v in z], dtype=np.int64)
        else:
            zv = np.zeros(J, dtype=np.int64)
        zv = env.project_feasible(x, zv)

        self.stats["build_ms"].append(build_ms)
        self.stats["solve_ms"].append(solve_ms)
        self.stats["status"].append(pulp.LpStatus[status])
        self.stats["gap"].append(0.0 if pulp.LpStatus[status] == "Optimal" else np.nan)
        self.stats["n_int_vars"].append(2 * J)
        return x, zv


# ===========================================================================
#  Demand model used by the MPC rollout (fitted offline, never the oracle)
# ===========================================================================

class EmpiricalDemandModel:
    """Phase-indexed empirical demand distribution fitted from offline data.

    The controller must forecast demand to roll the state forward.  It is not
    allowed to query the simulator's generator.  We therefore fit, for each
    seasonal phase p = t mod P, the empirical distribution of realised demand
    observed in the OFFLINE TRAINING EPISODES ONLY, and sample from it during
    the rollout.
    """

    def __init__(self, df, params):
        self.P = params["P"]
        self.J = params["J"]
        cols = [f"demand_wh{j}" for j in range(self.J)]
        self.pool = {}
        for phase in range(self.P):
            sel = df[(df["timestep"] % self.P) == phase]
            vals = sel[cols].to_numpy().ravel() if len(sel) else np.array([0])
            self.pool[phase] = vals.astype(np.int64)
        self.mean = {p: float(v.mean()) for p, v in self.pool.items()}

    def sample(self, t, shape, rng):
        pool = self.pool[t % self.P]
        return rng.choice(pool, size=shape)

    def expected(self, t):
        return self.mean[t % self.P]


# ===========================================================================
#  Surrogate-based controllers
# ===========================================================================

def guided_pool(env, x, N, rng, guided_frac=0.5, width=2):
    """Mixture proposal: (1-alpha) exact-uniform draws + alpha local perturbations
    of the structured anchors (zero / fill / demand-cover / base-stock).

    Reviewer 1 comment 9 and Reviewer 2 both ask for a search strategy that
    scales better than blind uniform sampling in a large action space.  This is
    the cheapest such strategy: it costs one extra projection per candidate and
    needs no extra network evaluations.
    """
    anchors = canonical_candidates(env, x)
    n_g = int(N * guided_frac)
    n_u = N - n_g
    smp = FeasibleSampler(env.headroom(), env.availability(x))
    parts = [anchors]
    if n_u > 0:
        parts.append(smp.sample(n_u, rng))
    if n_g > 0:
        base = anchors[rng.integers(0, len(anchors), size=n_g)]
        pert = base + rng.integers(-width, width + 1, size=base.shape)
        h = env.headroom()
        A = env.availability(x)
        pert = np.clip(pert, 0, h)
        tot = pert.sum(1)
        over = tot > A
        if over.any():
            sc = np.where(over, A / np.maximum(tot, 1), 1.0)[:, None]
            pert = np.floor(pert * sc).astype(np.int64)
        parts.append(pert)
    return np.unique(np.concatenate(parts, axis=0), axis=0)


def _dense_features(fs, ws, t, x, z):
    """Assemble the dense feature block in the exact training column order."""
    return np.concatenate([fs[:, None], ws, np.full((len(fs), 1), t, dtype=np.float32),
                           x[:, None], z], axis=1).astype(np.float32)


def _greedy_fill_vec(fs, ws, wh_cap, factory_cap, prod_max, s_trigger):
    """Vectorised base-stock rollout policy. Returns (x, z) for a batch of states."""
    M, J = ws.shape
    h = np.minimum(wh_cap, np.maximum(0, wh_cap - ws))
    need = np.where(ws < s_trigger, h, 0)
    x = np.clip(need.sum(1) - fs + s_trigger, 0, prod_max).astype(np.int64)
    A = np.minimum(fs + x, factory_cap)
    tot = need.sum(1)
    scale = np.where(tot > A, np.divide(A, np.maximum(tot, 1)), 1.0)[:, None]
    z = np.floor(need * scale).astype(np.int64)
    # distribute the floor remainder greedily (largest fractional part first)
    frac = need * scale - z
    rem = (np.minimum(tot, A) - z.sum(1)).astype(np.int64)
    if rem.max() > 0:
        order = np.argsort(-frac, axis=1)
        for i in np.nonzero(rem > 0)[0]:
            for k in range(int(rem[i])):
                j = order[i, k % J]
                if z[i, j] < h[i, j]:
                    z[i, j] += 1
    return x, np.minimum(z, h)


class CNNSSC:
    """One-step surrogate sampling controller (the original submission's method).

    Retained as an ablation of CNN-MPC with horizon H = 1 and no terminal value.
    """

    def __init__(self, surrogate, ppo, params, n_candidates=500, seed=0,
                 use_canonical=True, proposal="uniform", guided_frac=0.5,
                 name=None):
        self.sur, self.ppo, self.params = surrogate, ppo, params
        self.N = n_candidates
        self.rng = np.random.default_rng(seed)
        self.use_canonical = use_canonical
        self.proposal, self.guided_frac = proposal, guided_frac
        self.name = name or f"CNN-SSC (N={n_candidates})"
        self.timing = dict(prod_ms=[], sample_ms=[], score_ms=[], total_ms=[])

    def _pool(self, env, x):
        if self.proposal == "guided":
            return guided_pool(env, x, self.N, self.rng, self.guided_frac)
        smp = FeasibleSampler(env.headroom(), env.availability(x))
        cands = smp.sample(self.N, self.rng)
        if self.use_canonical:
            cands = np.concatenate([canonical_candidates(env, x), cands], axis=0)
        return np.unique(cands, axis=0)

    def act(self, obs, env):
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        x = self.ppo.production(obs)
        self.timing["prod_ms"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        cands = self._pool(env, x)
        self.timing["sample_ms"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        M = len(cands)
        hist = np.stack(list(env.demand_history))[::-1]        # lag1..lagtau
        ds = np.repeat(hist[None], M, axis=0).astype(np.float32)
        dense = _dense_features(np.full(M, env.factory_stock, np.float32),
                                np.repeat(env.wh_stocks[None], M, 0).astype(np.float32),
                                env.t, np.full(M, x, np.float32), cands)
        pred = self.sur.score(ds, dense)
        self.timing["score_ms"].append((time.perf_counter() - t0) * 1e3)
        self.timing["total_ms"].append((time.perf_counter() - t_all) * 1e3)
        return x, cands[int(np.argmin(pred))]


class CNNMPC:
    """Genuine receding-horizon sampling MPC.

    At every period t the controller solves

        min_{z in A(s_t,x_t)}  E[ c(s_t,x_t,z)
                                  + sum_{k=1}^{H-1} gamma^k c(s_{t+k}, pi_r(s_{t+k}))
                                  + gamma^H V(s_{t+H}) ]

    where the expectation is over S demand scenarios drawn from the offline
    demand model, the state is propagated with the *known* deterministic
    inventory dynamics (Eqs. 4-5), stage costs are supplied by the one-step
    surrogate, pi_r is a fixed cheap rollout policy, and V is a second network
    trained on the K-step discounted cost-to-go.  Only the first-stage decision
    is executed; the problem is re-solved at t+1.  This is a receding horizon in
    the standard MPC sense and directly addresses Reviewer 1 comment 3 and the
    corresponding comment of Reviewer 2.
    """

    def __init__(self, surrogate, terminal, ppo, params, demand_model,
                 n_candidates=500, horizon=3, n_scenarios=4, gamma=0.9,
                 seed=0, use_canonical=True, proposal="uniform",
                 guided_frac=0.5, name=None):
        self.sur, self.term, self.ppo = surrogate, terminal, ppo
        self.params, self.dm = params, demand_model
        self.N, self.H, self.S, self.gamma = n_candidates, horizon, n_scenarios, gamma
        self.rng = np.random.default_rng(seed)
        self.use_canonical = use_canonical
        self.proposal, self.guided_frac = proposal, guided_frac
        self.name = name or f"CNN-MPC (N={n_candidates}, H={horizon})"
        self.timing = dict(prod_ms=[], sample_ms=[], score_ms=[], total_ms=[])

    def _pool(self, env, x):
        if self.proposal == "guided":
            return guided_pool(env, x, self.N, self.rng, self.guided_frac)
        smp = FeasibleSampler(env.headroom(), env.availability(x))
        cands = smp.sample(self.N, self.rng)
        if self.use_canonical:
            cands = np.concatenate([canonical_candidates(env, x), cands], axis=0)
        return np.unique(cands, axis=0)

    def act(self, obs, env):
        t_all = time.perf_counter()
        p = self.params
        J, tau = env.J, env.tau

        t0 = time.perf_counter()
        x0 = self.ppo.production(obs)
        self.timing["prod_ms"].append((time.perf_counter() - t0) * 1e3)

        t0 = time.perf_counter()
        cands = self._pool(env, x0)
        self.timing["sample_ms"].append((time.perf_counter() - t0) * 1e3)
        M = len(cands)

        t0 = time.perf_counter()
        hist0 = np.stack(list(env.demand_history))[::-1].astype(np.float32)   # (tau,J)

        # ---- stage 0: score every candidate once ----
        ds0 = np.repeat(hist0[None], M, axis=0)
        dense0 = _dense_features(np.full(M, env.factory_stock, np.float32),
                                 np.repeat(env.wh_stocks[None], M, 0).astype(np.float32),
                                 env.t, np.full(M, x0, np.float32), cands)
        total = self.sur.score(ds0, dense0).astype(np.float64)                # (M,)

        steps_left = env.T - env.t - 1
        H = min(self.H, steps_left + 1)
        if H > 1 or steps_left > 0:
            S = self.S
            B = M * S
            fs = np.minimum(env.factory_stock + x0, p["factory_cap"]) - cands.sum(1)
            fs = np.repeat(fs, S).astype(np.float32)
            ws0 = np.minimum(env.wh_stocks[None] + cands, p["wh_cap"])
            ws = np.repeat(ws0, S, axis=0).astype(np.float32)
            hist = np.repeat(hist0[None], B, axis=0).copy()
            fut = np.zeros(B, dtype=np.float64)

            # Common random numbers: the SAME S demand paths are used for every
            # candidate, so the comparison between candidates is paired and the
            # Monte-Carlo noise cancels in the difference.  Without this the
            # rollout term is pure noise and multi-step lookahead hurts.
            d = np.tile(self.dm.sample(env.t, (S, J), self.rng), (M, 1)).astype(np.float32)
            ws = ws - d
            hist = np.concatenate([d[:, None, :], hist[:, :-1, :]], axis=1)

            s_trig = float(p["D"])
            for k in range(1, H):
                tk = env.t + k
                xk, zk = _greedy_fill_vec(fs.astype(np.int64), ws.astype(np.int64),
                                          p["wh_cap"], p["factory_cap"],
                                          p["prod_max"], s_trig)
                dense = _dense_features(fs, ws, tk, xk.astype(np.float32),
                                        zk.astype(np.float32))
                fut += (self.gamma ** k) * self.sur.score(hist, dense)
                fs = (np.minimum(fs + xk, p["factory_cap"]) - zk.sum(1)).astype(np.float32)
                dk = np.tile(self.dm.sample(tk, (S, J), self.rng), (M, 1)).astype(np.float32)
                ws = (np.minimum(ws + zk, p["wh_cap"]) - dk).astype(np.float32)
                hist = np.concatenate([dk[:, None, :], hist[:, :-1, :]], axis=1)

            # ---- terminal cost-to-go ----
            if self.term is not None and env.t + H < env.T:
                tk = min(env.t + H, env.T - 1)
                xk, zk = _greedy_fill_vec(fs.astype(np.int64), ws.astype(np.int64),
                                          p["wh_cap"], p["factory_cap"],
                                          p["prod_max"], s_trig)
                dense = _dense_features(fs, ws, tk, xk.astype(np.float32),
                                        zk.astype(np.float32))
                fut += (self.gamma ** H) * self.term.score(hist, dense)

            total = total + fut.reshape(M, S).mean(axis=1)

        self.timing["score_ms"].append((time.perf_counter() - t0) * 1e3)
        self.timing["total_ms"].append((time.perf_counter() - t_all) * 1e3)
        return x0, cands[int(np.argmin(total))]
