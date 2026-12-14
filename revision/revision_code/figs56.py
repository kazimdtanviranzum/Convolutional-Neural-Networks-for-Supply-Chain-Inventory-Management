import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import SETTINGS, MCFG
R = "results"; H = {s: int(MCFG[s]["horizon"]) for s in SETTINGS}
ragg = pd.concat([pd.read_csv(f"{R}/rank_agg_{s}.csv") for s in SETTINGS])
main = {s: pd.read_csv(f"{R}/new_main_{s}.csv").set_index("policy") for s in SETTINGS}
sel = pd.read_csv(f"{R}/mitigation_round_selection.csv")
RD = {s: int(sel[(sel.setting == s) & (sel.selected == True)]["round"].iloc[0]) for s in SETTINGS}
short = {"small_bernoulli": "small_bern.", "small_custom": "small_cust.", "large_5w": "large_5w", "large_10w": "large_10w", "long_horizon_24": "long_hor._24", "high_backorder": "high_back."}
x = np.arange(len(SETTINGS)); w = 0.38
fig, ax = plt.subplots(2, 2, figsize=(10, 6.6))
g = lambda s, k, c: float(ragg[(ragg.setting == s) & ragg.tag.str.startswith(k)].iloc[0][c])
ax[0, 0].bar(x - w/2, [g(s, "CNN-MPC", "r2_pooled") for s in SETTINGS], w, label="Pooled $R^2$", color="#1b6ca8")
ax[0, 0].bar(x + w/2, [g(s, "CNN-MPC", "r2_centered") for s in SETTINGS], w, label="State-centered $R^2$", color="#d1495b")
ax[0, 0].set_ylim(0, 1.05); ax[0, 0].set_title("(a) Regression vs within-state accuracy (CNN-MPC states)", fontsize=9.5); ax[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
ax[0, 1].bar(x - w/2, [g(s, "random", "regret_pct") for s in SETTINGS], w, label="Random-policy states", color="#2e8b57")
ax[0, 1].bar(x + w/2, [g(s, "CNN-MPC", "regret_pct") for s in SETTINGS], w, label="CNN-MPC states", color="#edae49")
ax[0, 1].set_ylabel("One-step regret (%)"); ax[0, 1].set_title("(b) Ranking under controller-induced distribution shift", fontsize=9.5); ax[0, 1].legend(fontsize=8, frameon=False)
ex = lambda s, p: 100 * (main[s].loc[p, "mean_cost"] / main[s].loc["Exact one-step DP (fitted)", "mean_cost"] - 1)
w3 = 0.27
ax[1, 0].bar(x - w3, [ex(s, f"CNN-MPC H={H[s]} (N=200)") for s in SETTINGS], w3, label="CNN-MPC, sampled pool (N = 200)", color="#6a4c93")
ax[1, 0].bar(x, [ex(s, f"Anchors-only CNN-MPC H={H[s]}") for s in SETTINGS], w3, label="CNN-MPC, five anchors only", color="#00798c")
ax[1, 0].bar(x + w3, [ex(s, f"EC-MPC H={H[s]} (N=200)") for s in SETTINGS], w3, label="Same controller, exact expected cost", color="#999999")
ax[1, 0].axhline(0, color="k", lw=.8); ax[1, 0].set_ylabel("Cost vs exact one-step DP (%)")
ax[1, 0].set_title("(c) The binding constraint is the surrogate, not the search", fontsize=9.5); ax[1, 0].legend(fontsize=7.5, frameon=False)
dg = pd.read_csv(f"{R}/mitigation_dagger_episodes.csv")
dr = {s: (main[s].loc["DRLBD", "mean_cost"] if "DRLBD" in main[s].index else None) for s in SETTINGS}
import os
if os.path.exists(f"{R}/new_main_large_10w_drlbd.csv"): dr["large_10w"] = pd.read_csv(f"{R}/new_main_large_10w_drlbd.csv").iloc[0].mean_cost
r0 = [100 * (dg[(dg.setting == s) & (dg["round"] == 0)].cost.mean() / dr[s] - 1) for s in SETTINGS]
r1 = [100 * (main[s].loc[f"CNN-MPC retrained r{RD[s]} (N=200)", "mean_cost"] / dr[s] - 1) for s in SETTINGS]
ax[1, 1].bar(x - w/2, r0, w, label="Offline surrogate (N = 200)", color="#1b6ca8"); ax[1, 1].bar(x + w/2, r1, w, label="After on-policy retraining", color="#d1495b")
ax[1, 1].axhline(0, color="k", lw=.8); ax[1, 1].set_ylabel("Cost vs DRLBD (%)"); ax[1, 1].set_title("(d) Effect of on-policy retraining", fontsize=9.5); ax[1, 1].legend(fontsize=8, frameon=False, loc="lower right")
for a in ax.ravel():
    a.set_xticks(x); a.set_xticklabels([short[s] for s in SETTINGS], fontsize=8, rotation=20); a.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig("figs/fig5_summary.png", dpi=220); plt.close(fig)

# Figure 6
fig, ax = plt.subplots(2, 3, figsize=(11, 6.4))
mk = {"Base-stock (s,S)": ("s", "#2e8b57", "Base-stock (s,S)"), "PPO production": ("v", "#999999", "PPO production"), "DRLBD": ("D", "#1b6ca8", "DRLBD (CBC)"),
      "DRLBD (HiGHS in-process)": ("d", "#5fa8d3", "DRLBD (HiGHS)"), "Exact one-step DP (fitted)": ("*", "#000000", "Exact one-step DP"),
      "EC-MPC": ("P", "#edae49", "EC-MPC (N = 200)"), "CNN-MPC": ("o", "#d1495b", "CNN-MPC (N = 25, 200, 500)"), "retrained": ("X", "#6a4c93", "CNN-MPC retrained")}
for a, s in zip(ax.ravel(), SETTINGS):
    t = pd.read_csv(f"{R}/timing_{s}.csv").set_index("policy")
    costs = main[s]["mean_cost"].to_dict()
    if s == "large_10w" and os.path.exists(f"{R}/new_main_large_10w_drlbd.csv"): costs["DRLBD"] = dr["large_10w"]
    for p, (m, c, lab) in mk.items():
        if p == "EC-MPC": ps = [f"EC-MPC H={H[s]} (N=200)"]
        elif p == "CNN-MPC": ps = [f"CNN-MPC H={H[s]} (N={n})" for n in (25, 200, 500)]
        elif p == "retrained": ps = [f"CNN-MPC retrained r{RD[s]} (N=200)"]
        elif p == "DRLBD (HiGHS in-process)": ps = [p]
        else: ps = [p]
        xs, ys = [], []
        for q in ps:
            cq = costs.get(q if q != "DRLBD (HiGHS in-process)" else "DRLBD")
            if q in t.index and cq is not None:
                xs.append(t.loc[q, "ms_per_decision"]); ys.append(cq)
        if xs:
            a.plot(xs, ys, m + ("-" if len(xs) > 1 else ""), color=c, ms=7 if m != "*" else 11, lw=1, label=lab)
    a.set_xscale("log"); a.set_title(s, fontsize=9.5); a.grid(alpha=.3); a.set_xlabel("ms per decision"); a.set_ylabel("Mean episode cost")
ax[0, 0].legend(fontsize=6.5, frameon=False)
fig.tight_layout(); fig.savefig("figs/fig6_cost_latency.png", dpi=220)
print("ok")
