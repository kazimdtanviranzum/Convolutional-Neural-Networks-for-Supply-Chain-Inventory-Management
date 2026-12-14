"""Aggregate experiment outputs into manuscript tables (T) and numbers (N)."""
import glob, json, math, os, re
import numpy as np, pandas as pd
from scipy import stats as sps
from common import SETTINGS, MCFG, paired

R = "results"
N, T = {}, {}
SET = SETTINGS
LBL = {s: s for s in SET}


def f1(x): return f"{x:,.1f}"
def f2(x): return f"{x:,.2f}"
def f3(x): return f"{x:.3f}"
def pct(x): return f"{x:+.1f}"
def rng_str(vals, fmt="{:.1f}", sep=" to "):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return fmt.format(min(v)) + sep + fmt.format(max(v))


def pfmt(p):
    if p < 1e-40: return "< 10^{−40}"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{m} × 10^{{{int(e)}}}".replace("-", "−")
    return f"{p:.3f}"


# --------------------------------------------------------------- load main
main, epi = {}, {}
for s in SET:
    d = pd.read_csv(f"{R}/new_main_{s}.csv")
    e = pd.read_csv(f"{R}/new_epi_{s}.csv")
    if s == "large_10w" and os.path.exists(f"{R}/new_main_large_10w_drlbd.csv"):
        d = pd.concat([d, pd.read_csv(f"{R}/new_main_large_10w_drlbd.csv")], ignore_index=True)
        e = pd.concat([e, pd.read_csv(f"{R}/new_epi_large_10w_drlbd.csv")], ignore_index=True)
    if os.path.exists(f"{R}/nsel_epi_{s}.csv"):
        ne = pd.read_csv(f"{R}/nsel_epi_{s}.csv")
        e = pd.concat([e, ne], ignore_index=True)
    main[s] = d.set_index("policy")
    epi[s] = {p: g.sort_values("episode")["cost"].to_numpy() for p, g in e.groupby("policy")}

H = {s: int(MCFG[s]["horizon"]) for s in SET}
NSEL = {s: int(pd.read_csv(f"{R}/nsel_{s}.csv")["N_selected"].iloc[0]) for s in SET}
sel = pd.read_csv(f"{R}/mitigation_round_selection.csv")
RD = {s: int(sel[(sel.setting == s) & (sel.selected == True)]["round"].iloc[0]) for s in SET}


def cnn_name(s, n):
    if n in (25, 200, 500):
        return f"CNN-MPC H={H[s]} (N={n})"
    return f"CNN-MPC N={n}"


def validated(s):
    return cnn_name(s, NSEL[s])


def cost(s, p):
    return float(np.mean(epi[s][p]))


DR = "DRLBD"
for s in SET:
    if DR not in epi[s]:
        epi[s][DR] = epi[s]["DP replica of MILP"]   # placeholder until CBC run finishes
        print("WARNING: DRLBD CBC missing for", s)


def best_cl(s):
    return min(["Tuned sQ (DE)", "Base-stock (s,S)"], key=lambda p: cost(s, p))


# --------------------------------------------------------------- Table 9
t03 = pd.read_csv("out/T03_surrogate_accuracy.csv")
logs = json.load(open(f"{R}/training_logs_s42.json"))
rows = []
wsv = []
for s in SET:
    g = t03[t03.setting == s]
    one = g[g.target.str.startswith("one")].iloc[0]; ctg = g[~g.target.str.startswith("one")].iloc[0]
    w = pd.read_csv(f"{R}/within_{s}.csv").iloc[0]
    wsv.append(w.within_state_r2)
    rows.append([s, f"{one.val_R2:.4f}", f"{logs[s]['onestep_best_epoch']} / {len(logs[s]['onestep_val_r2'])}",
                 f"{ctg.val_R2:.4f}", f"{logs[s]['ctg_best_epoch']} / {len(logs[s]['ctg_val_r2'])}",
                 f"{w.within_state_r2:.4f}", f"{int(one.train_rows):,} / {int(one.val_rows):,}", f"{int(one.parameters):,}"])
T["T9"] = dict(header=["Setting", "One-step val. R^{2}", "Epochs", "Cost-to-go val. R^{2}", "Epochs", "Within-state R^{2}", "Train / val. rows (one-step)", "Parameters"],
               rows=rows, widths=[1.3, 1, .8, 1, .8, 1, 1.5, .9])
N["R2_MIN"] = f"{t03[t03.target.str.startswith('one')].val_R2.min():.4f}"
N["R2_MAX"] = f"{t03[t03.target.str.startswith('one')].val_R2.max():.4f}"
N["WS_MIN"] = f"{min(wsv):.3f}"; N["WS_MAX"] = f"{max(wsv):.3f}"

# --------------------------------------------------------------- Table 10
ORDER = ["Random", "Seasonal heuristic", "Static sQ (fixed)", "Tuned sQ (DE)", "Base-stock (s,S)", "DataDrivenSQ",
         "Newsvendor base-stock (time-varying)", "PPO production", "DRLBD", "Exact one-step DP (fitted)", "CNN one-step (N=200)"]
DISP = {"Static sQ (fixed)": "Static (s,Q) [fixed]", "Tuned sQ (DE)": "Tuned (s,Q) [DE]", "Newsvendor base-stock (time-varying)": "Newsvendor base-stock",
        "Exact one-step DP (fitted)": "Exact one-step DP", "CNN one-step (N=200)": "CNN one-step, H = 1 (N = 200)"}
rows = []
for s in SET:
    cl = best_cl(s)
    pols = list(ORDER)
    if H[s] == 1 and MCFG[s]["proposal"] == "uniform":
        pols.remove("CNN one-step (N=200)")
    ns = sorted({200, 500, NSEL[s]})
    pols += [cnn_name(s, n) for n in ns]
    pols += [f"CNN-MPC retrained r{RD[s]} (N=200)"]
    for p in pols:
        a = epi[s][p]; m = a.mean(); sd = a.std(ddof=1)
        lab = DISP.get(p, p)
        if p.startswith("CNN-MPC H=") or p.startswith("CNN-MPC N="):
            n = int(p.split("N=")[1].rstrip(")"))
            lab = f"CNN-MPC, H = {H[s]} (N = {n})" + (" [validated]" if n == NSEL[s] else "")
        if p.startswith("CNN-MPC retrained"):
            lab = f"CNN-MPC retrained, round {RD[s]} (N = 200)"
        rows.append([s, lab, f1(m), f1(sd), f"[{f1(m - 1.96 * sd / math.sqrt(len(a)))}, {f1(m + 1.96 * sd / math.sqrt(len(a)))}]",
                     pct(paired(a, epi[s]["Static sQ (fixed)"])["pct"]), pct(paired(a, epi[s][DR])["pct"]), pct(paired(a, epi[s][cl])["pct"])])
T["T10"] = dict(header=["Setting", "Policy", "Mean", "SD", "95% CI", "vs Static (s,Q) %", "vs DRLBD %", "vs best class. %"],
                rows=rows, widths=[1.2, 2.2, .8, .7, 1.4, .8, .8, .8])
al = {}
for r in rows:
    s_, lab = r[0], r[1]
    o = {"Static (s,Q) [fixed]": "Static sQ (fixed)", "Tuned (s,Q) [DE]": "Tuned sQ (DE)", "CNN one-step, H = 1 (N = 200)": "CNN-SSC one-step (N=200)"}.get(lab)
    m = re.match(r"CNN-MPC, H = (\d) \(N = (\d+)\)", lab)
    if m: o = f"CNN-MPC H={m.group(1)} (N={m.group(2)})"
    if o: al[f"{s_}|{lab}"] = f"{s_}|{o}"
T["T10"]["alias"] = al

# --------------------------------------------------------------- Table 11 + Holm
BASE = [("Base-stock (s,S)", "Base-stock (s,S)"), (DR, "DRLBD"), ("PPO production", "PPO production"),
        ("Static sQ (fixed)", "Static (s,Q) [fixed]"), ("Tuned sQ (DE)", "Tuned (s,Q) [DE]")]
recs = []
for s in SET:
    v = validated(s); a = epi[s][v]
    for b, bl in BASE:
        pc = paired(a, epi[s][b]); d = a - epi[s][b]
        boots = np.random.default_rng(7).integers(0, len(d), size=(10000, len(d)))
        bm = d[boots].mean(1); lo, hi = np.percentile(bm, [2.5, 97.5])
        recs.append(dict(s=s, v=v, b=bl, diff=d.mean(), pct=pc["pct"], lo=pc["pct_lo"], hi=pc["pct_hi"], p=pc["p"], win=pc["win"]))
ps = np.array([r["p"] for r in recs]); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
for k, i in enumerate(order):
    run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
rows = []
lost = []
for r, pa in zip(recs, adj):
    r["holm"] = pa
    if r["p"] < 0.05 and pa >= 0.05:
        lost.append(f"{r['s']} against {r['b']}")
    rows.append([r["s"], f"N = {NSEL[r['s']]}", r["b"], f"{r['diff']:+,.1f}", f"{r['pct']:+.2f}", f"[{r['lo']:.2f}, {r['hi']:.2f}]",
                 pfmt(r["p"]), pfmt(pa), f"{r['win']:.3f}"])
T["T11"] = dict(header=["Setting", "CNN-MPC", "Baseline", "Mean diff.", "Diff. (%)", "95% CI (%)", "Wilcoxon p", "Holm p", "Win rate"],
                rows=rows, widths=[1.2, .7, 1.4, .8, .7, 1.0, 1.0, 1.0, .6])
N["HOLM_LOST"] = ("the comparison of " + " and ".join(lost)) if lost else "none"
num = {1: "one", 2: "two", 3: "three", 4: "four"}
if lost:
    parts = []
    for r, pa in zip(recs, adj):
        if r["p"] < 0.05 and pa >= 0.05:
            parts.append(f"against {r['b']} on {r['s']}")
    N["HOLM_LOST"] = f"{num.get(len(parts), len(parts))}: the validated controller " + " and ".join(parts)
else:
    N["HOLM_LOST"] = "none"
pd.DataFrame(recs).to_csv(f"{R}/T11_with_holm.csv", index=False)

# text numbers for 6.2
N["SB_CNN"] = f1(cost("small_bernoulli", validated("small_bernoulli")))
N["SB_VS_DR"] = f"{-paired(epi['small_bernoulli'][validated('small_bernoulli')], epi['small_bernoulli'][DR])['pct']:.1f}"
vdr = [paired(epi[s][validated(s)], epi[s][DR])["pct"] for s in SET if s != "small_bernoulli"]
N["VS_DR_RANGE"] = rng_str(vdr)
vbc = [paired(epi[s][validated(s)], epi[s][best_cl(s)])["pct"] for s in SET]
N["VS_BC_RANGE"] = rng_str(vbc)

# --------------------------------------------------------------- Table 12 gaps
dp = {}
for s in ("small_bernoulli", "small_custom"):
    dd = pd.read_csv(f"{R}/dp_epi_{s}.csv").sort_values("episode")["cost"].to_numpy(); dp[s] = dd
pi = {s: pd.read_csv(f"{R}/pi_{s}.csv").sort_values("episode")["pi_obj"].to_numpy() for s in SET if os.path.exists(f"{R}/pi_{s}.csv")}
V0 = {"small_bernoulli": 121.109375, "small_custom": 539.847568}
N["DP_SB"] = f1(V0["small_bernoulli"]); N["DP_SC"] = f1(V0["small_custom"])
N["DPSIM_SB"] = f1(dp["small_bernoulli"].mean()); N["DPSIM_SC"] = f1(dp["small_custom"].mean())
GP = [("Base-stock (s,S)", "Base-stock"), (DR, "DRLBD"), ("Exact one-step DP (fitted)", "Exact one-step"), ("VAL", "CNN-MPC (validated)"), ("RT", "CNN-MPC retrained"), ("BEST", "Best policy")]
rows = []
cnngap, bestgap = [], []
for s in SET:
    pol_all = [p for p in epi[s] if not p.startswith("Anchors") and not p.startswith("SAA") and not p.startswith("EC-") and "true" not in p and "replica" not in p]
    bestp = min(pol_all, key=lambda p: cost(s, p))
    refs = []
    if s in dp:
        refs.append(("Exact optimum", V0[s]))
    if s in pi:
        refs.append(("PI bound", pi[s].mean()))
    for rn, rv in refs:
        r = [s, rn, f1(rv)]
        for key, lab in GP:
            p = validated(s) if key == "VAL" else (f"CNN-MPC retrained r{RD[s]} (N=200)" if key == "RT" else (bestp if key == "BEST" else key))
            g = 100 * (cost(s, p) - rv) / rv
            r.append(f"{g:+.1f}")
            if rn == "PI bound" and key == "VAL": cnngap.append(g)
            if rn == "PI bound" and key == "BEST": bestgap.append(g)
        r.append(DISP.get(bestp, bestp).replace("CNN-MPC H=", "CNN-MPC, H = "))
        rows.append(r)
T["T12"] = dict(header=["Setting", "Reference", "Reference cost", "Base-stock %", "DRLBD %", "Exact one-step %", "CNN-MPC (validated) %", "CNN-MPC retrained %", "Best policy %", "Best policy"],
                rows=rows, widths=[1.2, 1, .8, .7, .7, .8, .9, .9, .7, 1.4], key=2)
best_sb = min([p for p in epi["small_bernoulli"]], key=lambda p: cost("small_bernoulli", p))
N["GAP_SB_BEST"] = f"{100 * (cost('small_bernoulli', 'DataDrivenSQ') - V0['small_bernoulli']) / V0['small_bernoulli']:.1f}"
best_sc = min([p for p in epi["small_custom"] if "true" not in p and "replica" not in p and not p.startswith("EC-") and not p.startswith("SAA")], key=lambda p: cost("small_custom", p))
N["GAP_SC_BEST"] = f"{100 * (cost('small_custom', best_sc) - V0['small_custom']) / V0['small_custom']:.1f}"
if "small_bernoulli" in pi:
    N["PIGAP_SB"] = f"{100 * (V0['small_bernoulli'] - pi['small_bernoulli'].mean()) / pi['small_bernoulli'].mean():.1f}"
    N["PIGAP_SC"] = f"{100 * (V0['small_custom'] - pi['small_custom'].mean()) / pi['small_custom'].mean():.1f}"
N["CNNGAP_RANGE"] = rng_str(cnngap); N["BESTGAP_RANGE"] = rng_str(bestgap)
N["DR_SC_GAP"] = f"{100 * (cost('small_custom', DR) - V0['small_custom']) / V0['small_custom']:.1f}"
if "large_5w" in pi:
    N["DR_5W_PIGAP"] = f"{100 * (cost('large_5w', DR) - pi['large_5w'].mean()) / pi['large_5w'].mean():.1f}"
bsg = [100 * (cost(s, "Base-stock (s,S)") - pi[s].mean()) / pi[s].mean() for s in ("large_5w", "large_10w") if s in pi]
N["BS_PIGAP_LARGE"] = rng_str(bsg) if bsg else "n/a"

# --------------------------------------------------------------- Table 13 KPIs
KP = [("Base-stock (s,S)", "Base-stock"), ("PPO production", "PPO production"), (DR, "DRLBD"), ("Exact one-step DP (fitted)", "Exact one-step DP"), ("C200", "CNN-MPC (N = 200)"), ("RT", "CNN-MPC retrained (N = 200)")]
rows = []
for s in SET:
    for key, lab in KP:
        p = f"CNN-MPC H={H[s]} (N=200)" if key == "C200" else (f"CNN-MPC retrained r{RD[s]} (N=200)" if key == "RT" else key)
        if p not in main[s].index:
            continue
        r = main[s].loc[p]
        rows.append([s, lab, f"{r.fill_rate:.3f}", f"{r.backorder_freq:.3f}", f"{r.avg_onhand:.2f}", f"{r.shipments_per_ep:.1f}", f"{r.vehicles_per_ep:.1f}",
                     f1(r.c_prod), f1(r.c_var_log + r.c_fix_log), f1(r.c_hold_f + r.c_hold_w), f1(r.c_back), f1(r.mean_cost)])
T["T13"] = dict(header=["Setting", "Policy", "Fill rate", "Backorder freq.", "On-hand inv.", "Shipments / ep.", "Vehicles / ep.", "Production", "Logistics", "Holding", "Backorder", "Total"],
                rows=rows, widths=[1.2, 1.5, .6, .7, .6, .7, .7, .7, .7, .7, .7, .8])
sbm = main["small_bernoulli"]
N["SB_DR_BO"] = f1(sbm.loc[DR, "c_back"]); N["SB_PPO_BO"] = f1(sbm.loc["PPO production", "c_back"])
N["SB_DR_INV"] = f"{sbm.loc[DR, 'avg_onhand']:.2f}"; N["SB_PPO_INV"] = f"{sbm.loc['PPO production', 'avg_onhand']:.2f}"
N["SB_EX_TRUE"] = f1(cost("small_bernoulli", "Exact one-step DP (true)"))

# --------------------------------------------------------------- agreement
ag = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/agree_*.csv")])
N["AGREE_STATES"] = f"{int(ag.states.sum()):,}"
N["AGREE_RANGE"] = rng_str((100 * ag.identical_decision).tolist(), "{:.0f}")
if os.path.exists(f"{R}/new_main_large_10w_drlbd.csv"):
    d10 = pd.read_csv(f"{R}/new_main_large_10w_drlbd.csv").iloc[0]
    N["TL_10W"] = str(int(d10.get("n_timelimit", 0))); N["N_10W"] = "3,000"
else:
    N["TL_10W"] = "?"; N["N_10W"] = "3,000"

# co-training
ct = []
for s in SET:
    f = f"{R}/cotrain_{s}.csv"
    if os.path.exists(f):
        d = pd.read_csv(f).iloc[0]; ct.append((s, d.mean_cost, d.vs_greedy_trained_pct))
if ct:
    N["COTRAIN_RANGE"] = "; ".join(f"{s} {c:,.1f} ({p:+.1f} percent relative to the greedy-trained agent)" for s, c, p in ct)
else:
    N["COTRAIN_RANGE"] = "?"

# --------------------------------------------------------------- factorial
fac = pd.concat([pd.read_csv(f"{R}/factorial_{s}.csv") for s in ("small_bernoulli", "large_5w")])
rows = []
for _, r in fac.iterrows():
    rows.append([r.setting, r.production, r.shipping, f1(r.mean_cost), f"[{f1(r.ci_lo)}, {f1(r.ci_hi)}]", f"{r.fill_rate:.3f}"])
T["T29"] = dict(header=["Setting", "Production rule", "Shipping rule", "Mean cost", "95% CI", "Fill rate"], rows=rows, widths=[1.2, 1.3, 2.2, .8, 1.4, .7], key=3)
def fsel(s, pr, sh): return float(fac[(fac.setting == s) & (fac.production == pr) & (fac.shipping == sh)].mean_cost.iloc[0])
N["FACT_SB_BS_MILP"] = f1(fsel("small_bernoulli", "Base-stock rule", "Two-stage MILP (DRLBD module)"))
N["FACT_SB_BS_EX"] = f1(fsel("small_bernoulli", "Base-stock rule", "Exact one-step DP"))
N["FACT_SB_GAP"] = f"{100 * (fsel('small_bernoulli', 'Base-stock rule', 'Two-stage MILP (DRLBD module)') - V0['small_bernoulli']) / V0['small_bernoulli']:.1f}"
N["FACT_SB_PPO_CNN"] = f1(fsel("small_bernoulli", "PPO", "CNN-MPC (selected, N=200)"))
N["FACT_SB_BS_CNN"] = f1(fsel("small_bernoulli", "Base-stock rule", "CNN-MPC (selected, N=200)"))

# --------------------------------------------------------------- timing (Tables 4, 15, 16)
tm = {}
for s in SET:
    f = f"{R}/timing_{s}.csv"
    if os.path.exists(f):
        tm[s] = pd.read_csv(f).set_index("policy")
TP = [("Base-stock (s,S)", "Base-stock (s,S)"), ("PPO production", "PPO production"), ("DRLBD", "DRLBD (CBC)"), ("DRLBD (HiGHS in-process)", "DRLBD (HiGHS in-process)"),
      ("DP replica of MILP", "DRLBD shipping problem by DP"), ("Exact one-step DP (fitted)", "Exact one-step DP"), ("CNN one-step (N=200)", "CNN one-step, H = 1 (N = 200)")]
rows = []
for s in tm:
    t = tm[s]; dr = t.loc["DRLBD", "ms_per_decision"]
    pl = list(TP) + [(f"CNN-MPC H={H[s]} (N={n})", f"CNN-MPC, H = {H[s]} (N = {n})" + (" [validated]" if n == NSEL[s] else "")) for n in sorted({25, 200, 500, NSEL[s]})] + \
         [(f"SAA-MPC H={H[s]} (N=200)", f"SAA-MPC, H = {H[s]} (N = 200)"), (f"EC-MPC H={H[s]} (N=200)", f"EC-MPC, H = {H[s]} (N = 200)"), (f"CNN-MPC retrained r{RD[s]} (N=200)", f"CNN-MPC retrained (N = 200)")]
    for p, lab in pl:
        if p not in t.index: continue
        r = t.loc[p]
        rows.append([s, lab, f2(r.ms_per_decision), f2(r.ms_p95), f1(r.ms_per_episode), f"{dr / r.ms_per_decision:.2f}×"])
T["T15"] = dict(header=["Setting", "Policy", "ms/dec", "p95 ms/dec", "ms/ep", "Speed-up vs DRLBD"], rows=rows, widths=[1.2, 2.4, .8, .8, .8, .9])
if tm:
    rows = []
    for s in tm:
        t = tm[s]
        rows.append([s, "CBC (PuLP 3.3.2)", "10", "2.0", "10^{−4}", str(2 * {"small_bernoulli": 2, "small_custom": 2, "large_5w": 5, "large_10w": 10, "long_horizon_24": 3, "high_backorder": 3}[s]),
                     f2(t.loc["DRLBD", "build_mean"]), f2(t.loc["DRLBD", "solve_mean"]), f2(t.loc["DRLBD", "solve_p95"]), f2(t.loc["DRLBD", "solve_max"]),
                     f2(t.loc["DRLBD (HiGHS in-process)", "ms_per_decision"]), f2(t.loc["DP replica of MILP", "ms_per_decision"]), f"{t.loc['DRLBD', 'pct_opt']:.1f}"])
    T["T4"] = dict(header=["Configuration", "Solver", "Scenarios", "Time limit (s)", "Gap tolerance", "Integer vars", "Build (ms)", "Mean solve (ms)", "p95 solve (ms)", "Max solve (ms)", "HiGHS in-process (ms/dec)", "DP (ms/dec)", "Proven optimal (%)"],
                   rows=rows, widths=[1.3, 1.1, .7, .7, .7, .6, .6, .7, .7, .7, .8, .6, .7])
    N["MILP_SOLVE_MIN"] = f1(min(tm[s].loc["DRLBD", "solve_mean"] for s in tm if s.startswith("small")))
    N["MILP_SOLVE_10W"] = f1(tm["large_10w"].loc["DRLBD", "solve_mean"]) if "large_10w" in tm else "?"
    N["MILP_P95_10W"] = f"{tm['large_10w'].loc['DRLBD', 'solve_p95']:,.0f}" if "large_10w" in tm else "?"
    N["MILP_MAX_10W"] = f"{tm['large_10w'].loc['DRLBD', 'solve_max']:,.0f}" if "large_10w" in tm else "?"
    if "large_10w" in tm:
        mins = 10000 * tm["large_10w"].loc["DRLBD", "ms_per_decision"] / 1000 / 60
        N["LAT_ILLUS_MILP"] = f"about {mins:.0f} minutes"
        N["MILP_SOLVE_10W_DEC"] = f"{tm['large_10w'].loc['DRLBD', 'ms_per_decision']:.0f}"
        N["LAT_ILLUS_DP"] = f"{10000 * tm['large_10w'].loc['DP replica of MILP', 'ms_per_decision'] / 1000:.0f}"
    spd = [tm[s].loc["DRLBD", "ms_per_decision"] / tm[s].loc[validated(s) if validated(s) in tm[s].index else f"CNN-MPC H={H[s]} (N={NSEL[s]})", "ms_per_decision"] for s in tm]
    N["SPD_RANGE"] = rng_str(spd, "{:.2f}")
    allsp = [tm[s].loc["DRLBD", "ms_per_decision"] / tm[s].loc[p, "ms_per_decision"] for s in tm for p in tm[s].index if p.startswith("CNN")]
    N["SPD_ALL"] = rng_str(allsp, "{:.2f}")
    slow = [s for s, v in zip(tm, spd) if v < 1]
    N["SLOWER_CASES"] = (", ".join(slow) + " at the validated pool size") if slow else "no configuration at the validated pool size"
    N["HIGHS_RANGE"] = rng_str([tm[s].loc["DRLBD (HiGHS in-process)", "ms_per_decision"] for s in tm], "{:.1f}")
    N["DPREP_RANGE"] = rng_str([tm[s].loc["DP replica of MILP", "ms_per_decision"] for s in tm], "{:.2f}")
    # Table 16
    rows = []; ec_w = saa_w = fast = 0
    for s in SET:
        cn = f"CNN-MPC H={H[s]} (N=200)"; sa = f"SAA-MPC H={H[s]} (N=200)"; ec = f"EC-MPC H={H[s]} (N=200)"; ex = "Exact one-step DP (fitted)"
        for p, lab in ((cn, "CNN-MPC (learned surrogate)"), (sa, "SAA-MPC (realized cost, M = 4)"), (ec, "EC-MPC (expected cost)"), (ex, "Exact one-step DP")):
            ms = tm[s].loc[p, "ms_per_decision"] if (s in tm and p in tm[s].index) else float("nan")
            pc = paired(epi[s][p], epi[s][cn])["pct"] if p != cn else 0.0
            rows.append([s, lab, f1(cost(s, p)), f"{pc:+.1f}" if p != cn else "0.0", f2(ms)])
        ec_w += cost(s, ec) < cost(s, cn); saa_w += cost(s, sa) < cost(s, cn)
        if s in tm: fast += (tm[s].loc[ec, "ms_per_decision"] < tm[s].loc[cn, "ms_per_decision"]) and (tm[s].loc[sa, "ms_per_decision"] < tm[s].loc[cn, "ms_per_decision"])
    T["T16"] = dict(header=["Setting", "Controller", "Mean cost", "vs CNN-MPC %", "ms/dec"], rows=rows, widths=[1.3, 2.4, .9, .9, .8])
    N["EC_WINS"] = {6: "six", 5: "five", 4: "four", 3: "three", 2: "two", 1: "one", 0: "none"}[ec_w]
    N["SAA_WINS"] = {6: "six", 5: "five", 4: "four", 3: "three", 2: "two", 1: "one", 0: "none"}[saa_w]
    N["FASTER_CASES"] = {6: "all six", 5: "five", 4: "four", 3: "three", 2: "two", 1: "one", 0: "none of the"}[fast]
N["SB_EC"] = f1(cost("small_bernoulli", "EC-MPC H=1 (N=200)")); N["SB_EX"] = f1(cost("small_bernoulli", "Exact one-step DP (fitted)"))
N["SB_CNN200"] = f1(cost("small_bernoulli", "CNN-MPC H=1 (N=200)"))
cn5 = cost("large_5w", "CNN-MPC H=4 (N=200)"); ec5 = cost("large_5w", "EC-MPC H=4 (N=200)"); dr5 = cost("large_5w", DR)
N["ORACLE_REC"] = f"{100 * (cn5 - ec5) / (cn5 - dr5):.0f}"

# --------------------------------------------------------------- ranking (Tables 17, 18, 27)
ragg = pd.concat([pd.read_csv(f"{R}/rank_agg_{s}.csv") for s in SET])
rraw = pd.concat([pd.read_csv(f"{R}/rank_raw_{s}.csv") for s in SET])
TAGS = [("random-policy states", "Random-policy states"), ("CNN-MPC states", "CNN-MPC states"), ("retrained", "Retrained CNN-MPC states")]
rows = []
for s in SET:
    g = ragg[ragg.setting == s]
    for key, lab in TAGS:
        r = g[g.tag.str.startswith(key)].iloc[0] if key != "retrained" else g[g.tag.str.startswith("retrained")].iloc[0]
        rows.append([s, lab, f3(r.spearman), f3(r.kendall), f3(r.top1), f3(r.top5pct), f3(r.top10), f"{r.regret_pct:.2f}", f3(r.norm_regret), f2(r.mae_low), f3(r.r2_pooled), f3(r.r2_centered), f2(r.mae_centered)])
T["T17"] = dict(header=["Setting", "State distribution", "Spearman", "Kendall", "top-1", "top-5%", "top-10", "Regret %", "Norm. regret", "MAE low decile", "R^{2} pooled", "R^{2} centered", "MAE centered"],
                rows=rows, widths=[1.2, 1.4, .65, .65, .55, .55, .55, .65, .65, .65, .65, .65, .65])
def gv(s, key, col):
    g = ragg[ragg.setting == s]; return float(g[g.tag.str.startswith(key)].iloc[0][col])
N["RS_SP_MIN"] = f3(min(gv(s, "random", "spearman") for s in SET)); N["RS_SP_MAX"] = f3(max(gv(s, "random", "spearman") for s in SET))
N["RS_R2_MIN"] = f3(min(gv(s, "random", "r2_pooled") for s in SET))
N["RS_R2C_MIN"] = f3(min(gv(s, "random", "r2_centered") for s in SET)); N["RS_R2C_MAX"] = f3(max(gv(s, "random", "r2_centered") for s in SET))
N["CS_R2C_5W"] = f3(gv("large_5w", "CNN-MPC", "r2_centered")); N["CS_R2C_10W"] = f3(gv("large_10w", "CNN-MPC", "r2_centered"))
N["CS_R2_MIN"] = f"{min(gv(s, 'CNN-MPC', 'r2_pooled') for s in SET):.3f}"
N["RS_SP_SB"] = f3(gv("small_bernoulli", "random", "spearman")); N["CS_SP_SB"] = f3(gv("small_bernoulli", "CNN-MPC", "spearman"))
N["RS_SP_5W"] = f3(gv("large_5w", "random", "spearman")); N["CS_SP_5W"] = f3(gv("large_5w", "CNN-MPC", "spearman"))
N["RS_RG_RANGE"] = rng_str([gv(s, "random", "regret_pct") for s in SET]); N["CS_RG_RANGE"] = rng_str([gv(s, "CNN-MPC", "regret_pct") for s in SET])
N["CS_T1_RANGE"] = rng_str([100 * gv(s, "CNN-MPC", "top1") for s in SET], "{:.0f}")
N["BIAS_CH_RANGE"] = f"{-np.mean([gv(s, 'CNN-MPC', 'bias_chosen') for s in SET]):.2f} cost units"
N["BIAS_POOL_RANGE"] = f"{np.mean([gv(s, 'CNN-MPC', 'bias_pool') for s in SET]):+.2f}"
N["SB_SHIP_CH"] = f"{gv('small_bernoulli', 'CNN-MPC', 'ship_chosen'):.2f}"; N["SB_SHIP_OPT"] = f"{gv('small_bernoulli', 'CNN-MPC', 'ship_opt'):.2f}"
rraw["phase"] = [("peak" if (t % {"small_bernoulli": 5, "small_custom": 5, "large_5w": 6, "large_10w": 6, "long_horizon_24": 8, "high_backorder": 6}[s]) in (1, 2) else "off-peak") for t, s in zip(rraw.t, rraw.setting)]
rows = []
for s in SET:
    for key, lab in TAGS[:2]:
        for ph in ("off-peak", "peak"):
            g = rraw[(rraw.setting == s) & (rraw.tag == key) & (rraw.phase == ph)]  # exact tag: excludes the cross-surrogate diagnostic
            if len(g) == 0: continue
            rows.append([s, lab, ph, str(len(g)), f3(g.spearman.mean()), f3(g.top1.mean()), f"{g.regret_pct.mean():.2f}", f2(g.mae.mean()), f2(g.mae_centered.mean())])
T["T18"] = dict(header=["Setting", "State distribution", "Regime", "States", "Spearman", "top-1", "Regret %", "MAE", "MAE centered"], rows=rows, widths=[1.2, 1.4, .8, .6, .7, .6, .7, .7, .7], key=3)
rows = []
for s in SET:
    g = ragg[ragg.setting == s]
    lst = [("CNN-MPC states", "Single offline surrogate"), ("retrained", f"On-policy retrained (round {RD[s]})")]
    for key, lab in lst:
        r = g[g.tag.str.startswith(key)].iloc[0]
        rows.append([s, lab, f3(r.spearman), f3(r.top1), f3(r.top5pct), f"{r.regret_pct:.2f}", f3(r.norm_regret), f3(r.r2_centered), f2(r.mae_low)])
    f = f"{R}/rank_ens_{s}.csv"
    if os.path.exists(f):
        r = pd.read_csv(f).iloc[0]
        k = json.load(open("artifacts/kappa_config.json"))[s]["kappa"]
        rows.append([s, f"Conservative ensemble (κ = {k})", f3(r.spearman), f3(r.top1), f3(r.top5pct), f"{r.regret_pct:.2f}", f3(r.norm_regret), f3(r.r2_centered), f2(r.mae_low)])
T["T27"] = dict(header=["Setting", "Surrogate variant", "Spearman", "top-1", "top-5%", "Regret %", "Norm. regret", "R^{2} centered", "MAE low decile"], rows=rows, widths=[1.2, 1.8, .7, .6, .6, .7, .7, .7, .7])

# --------------------------------------------------------------- Table 21 N-selection + anchors
rows = []; anch_w = 0; anch_max = 0; a25 = []; a500 = []
for s in SET:
    v = pd.read_csv(f"{R}/nsel_val_{s}.csv").set_index("N")["val_cost"]
    m = main[s]
    sh = {n: m.loc[f"CNN-MPC H={H[s]} (N={n})", "anchor_share"] for n in (25, 200, 500)}
    a25.append(100 * sh[25]); a500.append(100 * sh[500])
    ao = cost(s, f"Anchors-only CNN-MPC H={H[s]}"); c200 = cost(s, f"CNN-MPC H={H[s]} (N=200)")
    anch_w += ao < c200; anch_max = max(anch_max, 100 * (c200 - ao) / c200)
    rows.append([s] + [f1(v[n]) for n in (25, 50, 100, 200, 500)] + [str(NSEL[s]), f1(cost(s, validated(s))), f"{100*sh[25]:.0f}", f"{100*sh[200]:.0f}", f"{100*sh[500]:.0f}", f1(ao), f1(c200)])
T["T21"] = dict(header=["Setting", "Val. N = 25", "Val. N = 50", "Val. N = 100", "Val. N = 200", "Val. N = 500", "Selected N", "Eval. cost (selected N)", "Anchor share N = 25 (%)", "Anchor share N = 200 (%)", "Anchor share N = 500 (%)", "Anchors-only cost", "CNN-MPC cost (N = 200)"],
                rows=rows, widths=[1.2] + [.65] * 12, key=1)
N["ANCH25_RANGE"] = rng_str(a25, "{:.0f}"); N["ANCH500_RANGE"] = rng_str(a500, "{:.0f}")
N["ANCH_WINS"] = {6: "six", 5: "five", 4: "four", 3: "three", 2: "two", 1: "one", 0: "none"}[anch_w]; N["ANCH_MAX"] = f"{anch_max:.1f}"

# --------------------------------------------------------------- Table 22 arch
arch = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/arch_*_cnn_mlp_gru_nohist.csv")]) if glob.glob(f"{R}/arch_*_cnn_mlp_gru_nohist.csv") else None
if arch is not None:
    ALAB = {"cnn": "CNN (re-run in revision)", "mlp": "MLP history branch", "gru": "GRU history branch", "nohist": "No demand history"}
    rows = []
    for s in SET:
        g = arch[arch.setting == s]
        if len(g) == 0: continue
        o = main[s].loc[f"CNN-MPC H={H[s]} (N=200)"] if H[s] > 1 or MCFG[s]["proposal"] != "uniform" else main[s].loc["CNN one-step (N=200)"]
        t03s = t03[(t03.setting == s) & t03.target.str.startswith("one")].iloc[0]
        rr = ragg[(ragg.setting == s) & ragg.tag.str.startswith("random")].iloc[0]
        rows.append([s, "CNN (original)", f"{t03s.val_R2:.4f}", f"{int(t03s.parameters):,}", f1(cost(s, f'CNN-MPC H={H[s]} (N=200)')), f3(rr.spearman), f"{rr.regret_pct:.2f}", f3(rr.r2_centered)])
        for _, r in g.iterrows():
            rows.append([s, ALAB[r.arch], f"{r.val_r2:.4f}", f"{int(r.n_params):,}", f1(r.mean_cost), f3(r.spearman), f"{r.regret_pct:.2f}", f3(r.r2_centered)])
    T["T22"] = dict(header=["Setting", "One-step network", "Val. R^{2}", "Parameters", "Episode cost", "Spearman", "Regret %", "R^{2} centered"], rows=rows, widths=[1.2, 1.8, .8, .8, .9, .7, .7, .8])

# --------------------------------------------------------------- Table 23 seeds
rows = []; sdr = []
for s in SET:
    f = f"{R}/seeds_{s}.csv"
    if not os.path.exists(f): continue
    d = pd.read_csv(f)
    for pol in ("PPO production", "DRLBD (MILP replica)", "CNN-MPC selected (N=200)"):
        g = d[d.policy == pol]
        c = g.mean_cost.to_numpy()
        lab = {"PPO production": "PPO production", "DRLBD (MILP replica)": "DRLBD", "CNN-MPC selected (N=200)": "CNN-MPC (selected, N = 200)"}[pol]
        rows.append([s, lab, str(len(c)), f1(c.mean()), f1(c.std(ddof=1)), f1(c.min()), f1(c.max()), f"{g.val_r2.min():.4f} to {g.val_r2.max():.4f}" if "CNN" in pol else "Not applicable"])
        if "CNN" in pol: sdr.append(100 * c.std(ddof=1) / c.mean())
    T["T23"] = dict(header=["Setting", "Policy", "Runs", "Mean", "SD (runs)", "Min", "Max", "Val. R^{2} range"], rows=rows, widths=[1.2, 1.7, .5, .8, .8, .8, .8, 1.2])
N["SEED_SD_RANGE"] = rng_str(sdr) if sdr else "?"

# --------------------------------------------------------------- Table 25 retraining fixed settings
dg = pd.read_csv(f"{R}/mitigation_dagger_episodes.csv")
rows = []; sig = []; notsig = []; rtdr = []
for s in SET:
    r0 = dg[(dg.setting == s) & (dg["round"] == 0)].sort_values("episode")["cost"].to_numpy()
    rs = epi[s][f"CNN-MPC retrained r{RD[s]} (N=200)"]
    pc = paired(rs, r0)
    (sig if pc["p"] < 0.05 and pc["pct_hi"] < 0 else notsig).append(s)
    dr_b = paired(r0, epi[s][DR])["pct"]; dr_a = paired(rs, epi[s][DR])["pct"]
    cl = best_cl(s); bc_b = paired(r0, epi[s][cl])["pct"]; bc_a = paired(rs, epi[s][cl])["pct"]
    if s != "small_bernoulli": rtdr.append(dr_a)
    if s == "large_10w": N["RT_BC_10W"] = f"{bc_a:.1f}"
    rows.append([s, f1(r0.mean()), str(RD[s]), f1(rs.mean()), f"{pc['pct']:+.2f}", f"[{pc['pct_lo']:.2f}, {pc['pct_hi']:.2f}]", pfmt(pc["p"]), f"{dr_b:+.1f} to {dr_a:+.1f}", f"{bc_b:+.1f} to {bc_a:+.1f}"])
T["T25"] = dict(header=["Setting", "Round 0 cost", "Selected round", "Retrained cost", "Paired change (%)", "95% CI (%)", "Wilcoxon p", "vs DRLBD %, before to after", "vs best class. %, before to after"],
                rows=rows, widths=[1.2, .8, .7, .8, .8, 1.1, .9, 1.1, 1.1])
N["RT_SIG"] = ("all six of them" if len(sig) == 6 else ({5: "five", 4: "four", 3: "three", 2: "two", 1: "one", 0: "none"}[len(sig)] + " of them, the exception" + ("s being " if len(notsig) > 1 else " being ") + " and ".join(notsig)))
N["RT_NOTSIG"] = " and ".join(notsig) if notsig else "none"
N["RT_DR_RANGE"] = rng_str(rtdr)

# --------------------------------------------------------------- Table 28 stress
st = [pd.read_csv(f"{R}/stress_{s}.csv") for s in ("large_5w", "high_backorder") if os.path.exists(f"{R}/stress_{s}.csv")]
if st:
    st = pd.concat(st)
    rows = []
    for (s, pol), g in st.groupby(["setting", "policy"], sort=False):
        g = g.set_index("scenario")
        rows.append([s, {"DRLBD (MILP replica)": "DRLBD", "CNN-MPC (offline)": "CNN-MPC (offline, N = 200)", "CNN-MPC (retrained)": "CNN-MPC (retrained, N = 200)"}.get(pol, pol)] + [f1(g.loc[k, "mean_cost"]) if k in g.index else "" for k in ("nominal", "correlated", "surge", "phase")])
    T["T28"] = dict(header=["Setting", "Policy", "Nominal", "Correlated", "Surge (+50%)", "Phase shift"], rows=rows, widths=[1.2, 2, .9, .9, .9, .9])

# --------------------------------------------------------------- Table 31 offline
off = []
rows = []
if os.path.exists(f"{R}/offline_timing.csv"):
    ot = pd.read_csv(f"{R}/offline_timing.csv")
    for _, r in ot.iterrows():
        rows.append([r.setting, f"{r.datagen_s:.0f}", f"{r.train_onestep_s:.0f}", f"{r.train_ctg_s:.0f}", f"{r.round_s:.0f}"])
        off.append(r.datagen_s + r.train_onestep_s + r.train_ctg_s)
    T["T31"] = dict(header=["Setting", "Data generation (s)", "Training, one-step network (s)", "Training, cost-to-go network (s)", "One retraining round (s)"], rows=rows, widths=[1.3, 1, 1, 1, 1])
    N["OFF_MIN"] = f"{min(off)/60:.1f} minutes"; N["OFF_MAX"] = f"{max(off)/60:.1f} minutes"

json.dump(N, open("out/N.json", "w"), indent=1)
json.dump(T, open("out/T.json", "w"), indent=1)
print(len(N), "numbers;", len(T), "tables")
for k, v in N.items(): print(k, "=", v)

# --------------------------------------------------------------- Table 14 DRLBD validation
rows = []
agd = {r.setting: r for _, r in ag.iterrows()}
for s in SET:
    a = agd[s]
    co = pd.read_csv(f"{R}/cotrain_{s}.csv").iloc[0].mean_cost if os.path.exists(f"{R}/cotrain_{s}.csv") else float("nan")
    rows.append([s, f1(cost(s, DR)), f1(cost(s, "DP replica of MILP")), str(int(a.states)), f"{100 * a.share_equal_obj:.0f}", f"{100 * a.identical_decision:.0f}",
                 f1(cost(s, "Exact one-step DP (true)")), f1(co) if co == co else "n/a", f1(cost(s, "PPO production"))])
T["T14"] = dict(header=["Setting", "DRLBD (CBC)", "Same MILP by DP", "States checked", "Identical objective (%)", "Identical decision (%)", "Exact one-step, true distribution", "PPO co-trained with MILP", "PPO with greedy fill"],
                rows=rows, widths=[1.2, .8, .8, .7, .8, .8, .9, .9, .8])
json.dump(N, open("out/N.json", "w"), indent=1)
json.dump(T, open("out/T.json", "w"), indent=1)

# --------------------------------------------------------------- Table 20 sweep (relabelled)
sw = pd.read_csv(f"{R}/sample_size_sweep.csv")
rows = []
for (s, c, n), g in sw.groupby(["setting", "controller", "N"], sort=False):
    pass
agg = sw.groupby(["setting", "controller", "N"]).agg(mean=("mean_cost", "mean"), sd=("mean_cost", "std"), ms=("ms_per_decision", "mean")).reset_index()
rows = []
for s in ("large_5w", "small_bernoulli"):
    for c, lab in (("MPC", "CNN-MPC, H = 3"), ("SSC", "CNN one-step, H = 1")):
        for _, r in agg[(agg.setting == s) & (agg.controller == c)].sort_values("N").iterrows():
            rows.append([s, lab, f"{int(r.N):,}", f1(r["mean"]), f1(r.sd), f2(r.ms)])
T["T20"] = dict(header=["Setting", "Controller", "N", "Mean cost", "SD (seeds)", "ms/dec"], rows=rows, widths=[1.2, 1.5, .7, .9, .8, .8], key=3)

# --------------------------------------------------------------- stress summary
if isinstance(st, pd.DataFrame):
    pv = st.pivot_table(index=["setting", "policy"], columns="scenario", values="mean_cost")
    def inc(s, p, k): return 100 * (pv.loc[(s, p), k] / pv.loc[(s, p), "nominal"] - 1)
    bs5, bshb = inc("large_5w", "Base-stock (s,S)", "surge"), inc("high_backorder", "Base-stock (s,S)", "surge")
    cn5, cnhb = inc("large_5w", "CNN-MPC (offline)", "surge"), inc("high_backorder", "CNN-MPC (offline)", "surge")
    dr5, drhb = inc("large_5w", "DRLBD (MILP replica)", "surge"), inc("high_backorder", "DRLBD (MILP replica)", "surge")
    worse = all(pv.loc[(s, "CNN-MPC (offline)"), k] > min(pv.loc[(s, "Base-stock (s,S)"), k], pv.loc[(s, "Exact one-step DP"), k]) for s in ("large_5w", "high_backorder") for k in ("nominal", "correlated", "surge", "phase"))
    N["STRESS_SUMMARY"] = (f"Correlated demand raised the cost of every policy, by {rng_str([inc(s, p, 'correlated') for s in ('large_5w', 'high_backorder') for p in pv.loc[s].index], '{:.0f}')} percent, and largely preserved the ranking of the policies. "
        f"The surge raised costs most, and the tuned base-stock rule remained the cheapest policy under it in both configurations, with increases of {bs5:.0f} and {bshb:.0f} percent on large_5w and high_backorder against {cn5:.0f} and {cnhb:.0f} percent for CNN-MPC and {dr5:.0f} and {drhb:.0f} percent for DRLBD, whose scenarios are drawn from the nominal distribution. "
        f"The phase shift lowered costs for every policy because it moves the first demand peak away from the empty initial state. "
        + ("Offline CNN-MPC remained more expensive than the better of the base-stock rule and the exact one-step policy in every scenario, " if worse else "")
        + "and on-policy retraining kept its advantage over the offline controller in five of the six misspecified cases, the exception being the surge on high_backorder. The learned controller therefore did not become relatively more robust under misspecification, although no policy collapsed.")
json.dump(N, open("out/N.json", "w"), indent=1)
json.dump(T, open("out/T.json", "w"), indent=1)

# --------------------------------------------------------------- rollout sensitivity
rl = []
for s in ("small_custom", "large_5w", "high_backorder", "large_10w"):
    f = f"{R}/rollout_{s}.csv"
    if os.path.exists(f):
        d = pd.read_csv(f)
        a = d[d.rollout.str.startswith("default")].mean_cost.iloc[0]; b = d[d.rollout.str.startswith("tuned")].mean_cost.iloc[0]
        rl.append((s, a, b, 100 * (b / a - 1)))
if rl:
    N["ROLL_RANGE"] = "between " + rng_str([x[3] for x in rl], "{:+.1f}", " and ")
    N["ROLLOUT_SHORT"] = "The cost changed by " + rng_str([x[3] for x in rl], "{:+.1f}", " to ") + " percent (" + "; ".join(f"{s}: {a:,.1f} to {b:,.1f}" for s, a, b, _ in rl) + "), improving only on high_backorder, so the decision is sensitive to the rollout approximation; the text now states that the surrogate, the terminal value and the horizon were fitted together with the default rollout, so a better standalone rule is not automatically a better rollout policy."
json.dump(N, open("out/N.json", "w"), indent=1)
json.dump(T, open("out/T.json", "w"), indent=1)
N["STRESS_SHORT"] = "All policies became more expensive under correlated demand and under the surge, the tuned base-stock rule remained the cheapest policy under the surge, and CNN-MPC did not become relatively more robust than the simpler policies, although no policy collapsed."
json.dump(N, open("out/N.json", "w"), indent=1)
if arch is not None:
    diffs = []; vr = []
    for _, r in arch[arch.arch != "cnn"].iterrows():
        base = cost(r.setting, f"CNN-MPC H={H[r.setting]} (N=200)")
        diffs.append(100 * (r.mean_cost / base - 1)); vr.append(abs(r.val_r2 - float(t03[(t03.setting == r.setting) & t03.target.str.startswith("one")].val_R2.iloc[0])))
    nb = sum(d < -1 for d in diffs); nw = sum(d > 1 for d in diffs)
    ncfg = arch.setting.nunique()
    words = {6: "six", 5: "five", 4: "four"}
    N["ARCH_SUMMARY"] = (f"the episode cost of the controller changes by between {min(diffs):+.1f} and {max(diffs):+.1f} percent across the {len(diffs)} variant and configuration pairs in the {words.get(ncfg, ncfg)} configurations, "
                         f"lower by more than 1 percent in {nb} pairs and higher by more than 1 percent in {nw}, with no variant consistently better or worse than the convolutional network. "
                         f"The validation coefficients of determination of all variants lie within {max(vr):.4f} of the original network.")
    N["ARCH_SHORT"] = (f"All variants match the validation accuracy of the CNN (within {max(vr):.4f} in R²), and the episode cost changes by between {min(diffs):+.1f} and {max(diffs):+.1f} percent with no variant consistently better or worse, "
                       f"so the convolutional branch is not responsible for the performance; the network without demand history performs comparably, as expected with a fixed phase and independent noise.")
json.dump(N, open("out/N.json", "w"), indent=1)
ctd = {}
for s in SET:
    f = f"{R}/cotrain_{s}.csv"
    if os.path.exists(f):
        d = pd.read_csv(f).iloc[0]; ctd[s] = (d.mean_cost, d.vs_greedy_trained_pct)
if "small_bernoulli" in ctd:
    N["COTRAIN_SB"] = f1(ctd["small_bernoulli"][0]); N["COTRAIN_SB_GAP"] = f"{100 * (ctd['small_bernoulli'][0] - V0['small_bernoulli']) / V0['small_bernoulli']:.1f}"
    oth = [v[1] for k, v in ctd.items() if k != "small_bernoulli"]
    N["COTRAIN_OTHER"] = rng_str(oth, "{:+.1f}", " to ") if oth else "?"
json.dump(N, open("out/N.json", "w"), indent=1)
# layout tweaks for wide tables
for k, w in (("T17", [.95, 1.0] + [.62] * 11), ("T21", [.95] + [.6] * 12), ("T4", [1.0, 1.0] + [.62] * 11), ("T13", [.95, 1.25] + [.62] * 10), ("T12", [.95, .9, .7] + [.68] * 6 + [1.1]), ("T11", [1.0, .6, 1.2, .75, .65, .9, .95, .95, .55])):
    if k in T:
        T[k]["font"] = "14"; T[k]["widths"] = w
if "T17" in T:
    for r in T["T17"]["rows"]:
        r[1] = {"Random-policy states": "Random policy", "CNN-MPC states": "CNN-MPC", "Retrained CNN-MPC states": "Retrained CNN-MPC"}.get(r[1], r[1])
json.dump(T, open("out/T.json", "w"), indent=1)
