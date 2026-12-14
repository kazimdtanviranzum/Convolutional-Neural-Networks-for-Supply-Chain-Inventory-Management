"""(a) simulate the exact-DP optimal policy (two-warehouse settings) on the
evaluation block; (b) perfect-information lower bound per evaluation episode."""
import sys, time, numpy as np, pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from common import *

L = -80

class DPPolicy:
    name = "Exact DP optimum"
    def __init__(self, p, path):
        self.p = p; NI = p["wh_cap"] - L + 1; NF = p["factory_cap"] + 1
        self.pol = np.fromfile(path, dtype=np.uint8).reshape(p["T"], NF, NI, NI, 3)
        self.clamped = 0
    def act(self, obs, env):
        i1, i2 = env.wh_stocks
        if i1 < L or i2 < L: self.clamped += 1
        a = self.pol[env.t, env.factory_stock, max(i1, L) - L, max(i2, L) - L]
        return int(a[0]), np.array([a[1], a[2]], dtype=np.int64)

def demand_paths(p, n=250):
    env = SupplyChainEnv(p, seed=EVAL_BASE); out = []
    for e in range(n):
        env.reset(seed=EVAL_BASE + e)
        out.append(np.array([env.generate_demand(t) for t in range(p["T"])]))
    return out

def pi_bound(p, d, time_limit=60):
    T, J = d.shape
    # variable layout
    idx = {}; n = 0
    def add(key):
        nonlocal n; idx[key] = n; n += 1
    for t in range(T):
        add(("x", t)); add(("F", t))
        for j in range(J):
            for k in ("z", "y", "Ip", "In"): add((k, t, j))
    c = np.zeros(n); lb = np.zeros(n); ub = np.full(n, np.inf); integ = np.zeros(n)
    for t in range(T):
        c[idx[("x", t)]] = p["prod_cost"]; ub[idx[("x", t)]] = p["prod_max"]; integ[idx[("x", t)]] = 1
        c[idx[("F", t)]] = p["factory_storage_cost"]
        for j in range(J):
            c[idx[("z", t, j)]] = p["var_logistic_cost"]; integ[idx[("z", t, j)]] = 1; ub[idx[("z", t, j)]] = p["wh_cap"]
            c[idx[("y", t, j)]] = p["fixed_logistic_cost"]; integ[idx[("y", t, j)]] = 1
            c[idx[("Ip", t, j)]] = p["wh_storage_cost"]; c[idx[("In", t, j)]] = p["backorder_cost"]
    rows = []; lo = []; hi = []
    A = lil_matrix((4 * T * J + 3 * T, n))
    r = 0
    for t in range(T):
        # F_t = F_{t-1} + x_t - sum z ; F_t >= 0 (bounds) ; F_{t-1} + x_t <= cap
        A[r, idx[("F", t)]] = 1; A[r, idx[("x", t)]] = -1
        if t > 0: A[r, idx[("F", t - 1)]] = -1
        for j in range(J): A[r, idx[("z", t, j)]] = 1
        lo.append(0); hi.append(0); r += 1
        A[r, idx[("x", t)]] = 1
        if t > 0: A[r, idx[("F", t - 1)]] = 1
        lo.append(-np.inf); hi.append(p["factory_cap"]); r += 1
        for j in range(J):
            # Ip - In = Ip_{t-1} - In_{t-1} + z - d
            A[r, idx[("Ip", t, j)]] = 1; A[r, idx[("In", t, j)]] = -1; A[r, idx[("z", t, j)]] = -1
            if t > 0: A[r, idx[("Ip", t - 1, j)]] = -1; A[r, idx[("In", t - 1, j)]] = 1
            lo.append(-d[t, j]); hi.append(-d[t, j]); r += 1
            # headroom: z + I_{t-1} <= C
            A[r, idx[("z", t, j)]] = 1
            if t > 0: A[r, idx[("Ip", t - 1, j)]] = 1; A[r, idx[("In", t - 1, j)]] = -1
            lo.append(-np.inf); hi.append(p["wh_cap"]); r += 1
            # vehicles: V y >= z
            A[r, idx[("y", t, j)]] = p["vehicle_cap"]; A[r, idx[("z", t, j)]] = -1
            lo.append(0); hi.append(np.inf); r += 1
    A = A[:r].tocsr()
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(lb, ub),
               options=dict(time_limit=time_limit, mip_rel_gap=1e-6))
    bound = getattr(res, "mip_dual_bound", None)
    return res.fun, (bound if bound is not None else res.fun), res.status

name = sys.argv[1]; p = P(name)
rows = []
if p["J"] == 2:
    pol = DPPolicy(p, f"c/pol_{name}.bin")
    r = evaluate(pol, p)
    pd.DataFrame([dict(setting=name, policy="Exact DP optimum", episode=e, cost=c) for e, c in enumerate(r["costs"])]).to_csv(f"results/dp_epi_{name}.csv", index=False)
    print(name, "DP policy eval", r["mean_cost"], r["ci_lo"], r["ci_hi"], "clamped", pol.clamped, "ms", r["ms_per_decision"], flush=True)
    rows.append(row_of(r))
    pd.DataFrame(rows).to_csv(f"results/dp_main_{name}.csv", index=False)
paths = demand_paths(p)
pis = []; t0 = time.time()
for e, d in enumerate(paths):
    obj, bd, stt = pi_bound(p, d)
    pis.append(dict(setting=name, episode=e, pi_obj=obj, pi_bound=bd, status=stt))
    if e % 50 == 0: print(name, e, obj, bd, stt, round(time.time() - t0, 1), flush=True)
pd.DataFrame(pis).to_csv(f"results/pi_{name}.csv", index=False)
print(name, "PI mean", np.mean([x["pi_obj"] for x in pis]), "bound mean", np.mean([x["pi_bound"] for x in pis]), flush=True)
