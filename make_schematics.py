"""Figures 2 and 3: pipeline comparison and the CNN-MPC architecture/rollout."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.size": 8.5, "figure.dpi": 200})

INK, BLUE, RED, GREY, GREEN = "#22303c", "#1f6f9b", "#a33b3b", "#7d8994", "#3f8f5b"

def box(ax, x, y, w, h, txt, fc="#ffffff", ec=INK, fs=8.0, bold=False, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=fs, zorder=3,
            color=INK, fontweight="bold" if bold else "normal", linespacing=1.35)

def arrow(ax, p, q, c=INK, style="-|>", lw=1.1, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, lw=lw,
                                 color=c, linestyle=ls, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))

# ---------------------------------------------------------------- Figure 2 #
fig, ax = plt.subplots(figsize=(9.4, 4.0)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.3); ax.axis("off")
ax.text(0.05, 4.10, "DRLBD  (Stranieri, Fadda & Stella 2024)", fontsize=9.5,
        fontweight="bold", color=RED)
ax.plot([0, 10], [2.42, 2.42], color="#d8dee4", lw=1)
ax.text(0.05, 2.16, "CNN-MPC  (proposed)", fontsize=9.5, fontweight="bold", color=BLUE)

box(ax, 0.05, 3.15, 1.45, 0.72, "state $s(t)$", fc="#f4f6f8")
box(ax, 1.72, 3.15, 1.80, 0.72, "PPO production\nagent  →  $x(t)$", fc="#efe6f5")
box(ax, 3.74, 3.15, 3.15, 0.72, "two-stage stochastic MILP\n"
    "integer $z_j$, $y_j$;  $\\Sigma_j z_j \\leq A(t)$\n10 scenarios, solver in the loop",
    fc="#f7e9e9", ec=RED, fs=7.5)
box(ax, 7.11, 3.15, 1.25, 0.72, "execute\n$(x, z)$", fc="#f4f6f8")
for a, b in [((1.50,3.51),(1.72,3.51)), ((3.52,3.51),(3.74,3.51)), ((6.89,3.51),(7.11,3.51))]:
    arrow(ax, a, b)
ax.text(8.55, 3.51, "commercial\nsolver licence\nrequired at\ndeployment", ha="left",
        va="center", fontsize=7.0, color=RED)
ax.text(5.31, 2.87, "9–555 ms per decision;  95th percentile 2,011 ms at $J = 10$",
        ha="center", fontsize=7.6, color=RED, style="italic")

box(ax, 0.05, 1.15, 1.45, 0.72, "state $s(t)$", fc="#f4f6f8")
box(ax, 1.72, 1.15, 1.80, 0.72, "PPO production agent\n→ $x(t)$  (identical\nfrozen checkpoint)",
    fc="#efe6f5", fs=7.2)
box(ax, 3.74, 1.15, 1.52, 0.72, "candidates from\n$\\mathcal{A}(s,x)$,\nexact uniform",
    fc="#e8f1f6", ec=BLUE, fs=7.3)
box(ax, 5.48, 1.15, 1.52, 0.72, "$H$-step rollout,\n$M$ shared demand\nscenarios",
    fc="#e8f1f6", ec=BLUE, fs=7.3)
box(ax, 7.22, 1.15, 1.28, 0.72, "terminal value\n$\\hat V(s_{t+H})$",
    fc="#e8f1f6", ec=BLUE, fs=7.3)
box(ax, 8.72, 1.15, 1.23, 0.72, "argmin →\nexecute $z^*$", fc="#f4f6f8", fs=7.4)
for a, b in [((1.50,1.51),(1.72,1.51)), ((3.52,1.51),(3.74,1.51)),
             ((5.26,1.51),(5.48,1.51)), ((7.00,1.51),(7.22,1.51)), ((8.50,1.51),(8.72,1.51))]:
    arrow(ax, a, b, c=BLUE)
ax.text(9.95, 0.98, "1.9–48 ms per decision, bounded by\nnetwork size, $N$, $H$ and $M$",
        ha="right", va="top", fontsize=7.5, color=BLUE, style="italic")

box(ax, 3.74, 0.48, 3.26, 0.50, "CNN cost surrogate  $\\hat c_\\theta(s,x,z)$  —  batched, no solver",
    fc="#dff0e6", ec=GREEN, fs=7.7)
arrow(ax, (4.50, 0.98), (4.50, 1.15), c=GREEN, ls=(0,(3,2)))
arrow(ax, (6.24, 0.98), (6.24, 1.15), c=GREEN, ls=(0,(3,2)))
arrow(ax, (9.33, 1.15), (9.33, 0.16), c=BLUE, style="-", lw=0.9, ls=(0,(4,2)))
arrow(ax, (9.33, 0.16), (0.78, 0.16), c=BLUE, style="-", lw=0.9, ls=(0,(4,2)))
arrow(ax, (0.78, 0.16), (0.78, 1.15), c=BLUE, lw=0.9, ls=(0,(4,2)))
ax.text(2.90, 0.24, "receding horizon: only $z^*$ is executed, then re-solved at $t{+}1$",
        ha="left", fontsize=7.2, color=BLUE, style="italic")
fig.savefig("figures/F02_pipelines.png", bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- Figure 3 #
fig, ax = plt.subplots(figsize=(9.2, 3.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 4.3); ax.axis("off")
ax.text(0.05, 4.05, "(a) dual-branch cost surrogate", fontsize=9, fontweight="bold", color=INK)
ax.text(5.55, 4.05, "(b) use inside the receding-horizon controller", fontsize=9,
        fontweight="bold", color=INK)
ax.plot([5.35, 5.35], [0.1, 3.95], color="#d8dee4", lw=1)

box(ax, 0.05, 2.85, 1.55, 0.75, "demand history\n$d(t{-}1)\\ldots d(t{-}\\tau)$\n$(\\tau \\times J)$", fc="#f4f6f8", fs=7.3)
box(ax, 0.05, 1.55, 1.55, 0.75, "$I_F(t)$, $I_j(t)$, $t$,\n$x(t)$, $z_1..z_J$", fc="#f4f6f8", fs=7.3)
box(ax, 1.85, 2.85, 1.55, 0.75, "Conv1d 32 → 64\nReLU, avg-pool", fc="#e8f1f6", ec=BLUE, fs=7.3)
box(ax, 1.85, 1.55, 1.55, 0.75, "dense 128 → 64\nReLU, dropout 0.2", fc="#e8f1f6", ec=BLUE, fs=7.3)
box(ax, 3.62, 2.20, 1.05, 1.40, "merge\n128→64→1", fc="#dff0e6", ec=GREEN, fs=7.4)
box(ax, 3.62, 0.75, 1.05, 0.85, "$\\hat c_\\theta$   and\n$\\hat V$  (cost-\nto-go head)", fc="#dff0e6", ec=GREEN, fs=7.2)
for a, b in [((1.60,3.22),(1.85,3.22)), ((1.60,1.92),(1.85,1.92))]: arrow(ax, a, b)
arrow(ax, (3.40, 3.22), (3.62, 3.05)); arrow(ax, (3.40, 1.92), (3.62, 2.35))
arrow(ax, (4.14, 2.20), (4.14, 1.60), c=GREEN)
ax.text(2.62, 1.28, "≈ 37k parameters", ha="center", fontsize=7.2, color=GREY)

xs = [5.75, 7.05, 8.35]
lbl = ["$t$  (decision)", "$t{+}1$  (rollout)", "$t{+}H$  (terminal)"]
col = [BLUE, "#5b93b3", GREY]
for x, l, c in zip(xs, lbl, col):
    box(ax, x, 2.55, 1.15, 0.85, l, fc="#ffffff", ec=c, fs=7.3)
    box(ax, x, 1.42, 1.15, 0.70, "$\\hat c_\\theta$" if l.startswith("$t$") or "rollout" in l
        else "$\\hat V$", fc="#dff0e6", ec=GREEN, fs=8.2)
    arrow(ax, (x + .575, 2.55), (x + .575, 2.12), c=GREEN, ls=(0,(3,2)))
for i in range(2):
    arrow(ax, (xs[i]+1.15, 2.97), (xs[i+1], 2.97), c=col[i+1])
ax.text(6.62, 3.52, "known dynamics (4)–(5)  +  offline demand model", ha="center",
        fontsize=7.2, color=INK)
ax.text(7.35, 0.88, "$J(z) = \\hat c_\\theta(s_t,x,z) + \\sum_{k=1}^{H-1}\\gamma^k \\hat c_\\theta"
        "(s_{t+k},\\pi_r) + \\gamma^H \\hat V(s_{t+H})$", ha="center", fontsize=8.0, color=INK)
ax.text(7.35, 0.40, "candidates share the same $M$ demand paths (common random numbers)",
        ha="center", fontsize=7.2, color=BLUE, style="italic")
ax.text(7.35, 0.08, "only the first-stage $z^*$ is executed", ha="center",
        fontsize=7.2, color=GREY, style="italic")
fig.savefig("figures/F03_architecture.png", bbox_inches="tight"); plt.close(fig)
print("ok")
