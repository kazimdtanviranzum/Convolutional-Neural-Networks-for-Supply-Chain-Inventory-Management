import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
names = SETTINGS
cols = ["#1b6ca8", "#d1495b", "#2e8b57", "#edae49", "#6a4c93", "#00798c"]
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
logs = {}
for n, c in zip(names, cols):
    s1, s2 = cnn_of(n)
    h1, h2 = s1.history, s2.history
    e1 = np.arange(1, len(h1["val_r2"]) + 1); e2 = np.arange(1, len(h2["val_r2"]) + 1)
    ax[0].plot(e1, h1["val_r2"], "-o", ms=3, lw=1.2, color=c)
    b = int(np.argmax(h1["val_r2"])); ax[0].plot(e1[b], h1["val_r2"][b], "*", ms=9, color=c)
    ax[1].plot(e1, h1["train_loss"], "-o", ms=3, lw=1.2, color=c, label=n)
    ax[2].plot(e2, h2["val_r2"], "-o", ms=2.5, lw=1.0, color=c)
    b2 = int(np.argmax(h2["val_r2"])); ax[2].plot(e2[b2], h2["val_r2"][b2], "*", ms=9, color=c)
    logs[n] = dict(onestep_val_r2=h1["val_r2"], onestep_train_loss=h1["train_loss"], ctg_val_r2=h2["val_r2"], ctg_train_loss=h2["train_loss"],
                   onestep_best_epoch=int(np.argmax(h1["val_r2"])) + 1, ctg_best_epoch=int(np.argmax(h2["val_r2"])) + 1)
ax[0].set_title("(a) One-step target: validation $R^2$", fontsize=9.5)
ax[1].set_title("(b) One-step target: normalized training loss", fontsize=9.5)
ax[2].set_title("(c) Cost-to-go target: validation $R^2$", fontsize=9.5)
for a in ax: a.set_xlabel("Epoch"); a.grid(alpha=.3)
ax[0].set_ylabel("Validation $R^2$"); ax[1].set_ylabel("Training loss (MSE, standardized)"); ax[2].set_ylabel("Validation $R^2$")
ax[0].set_ylim(0.90, 1.0); ax[2].set_ylim(0.85, 1.0)
ax[1].legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout(); fig.savefig("figs/fig4_training_logs.png", dpi=220)
json.dump(logs, open("results/training_logs_s42.json", "w"), indent=1)
for n in names: print(n, logs[n]["onestep_best_epoch"], len(logs[n]["onestep_val_r2"]), round(max(logs[n]["onestep_val_r2"]),4), logs[n]["ctg_best_epoch"], len(logs[n]["ctg_val_r2"]), round(max(logs[n]["ctg_val_r2"]),4))
