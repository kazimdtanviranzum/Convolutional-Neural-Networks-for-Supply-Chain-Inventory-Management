"""
CNN surrogate cost models and their training procedure.

Two regression targets are supported (Reviewer 1 comment 2):
    target="cost"        one-step cost  c(t)                 [original submission]
    target="cost_to_go"  K-step discounted return  G_t       [revision]

FEATURE CONTRACT (Reviewer 1 comment 4)
---------------------------------------
The network sees exactly, and only:
    convolutional branch : d(t-1) .. d(t-tau)                   shape (tau, J)
    dense branch         : I_F(t), I_1(t)..I_J(t), t, x(t), z_1(t)..z_J(t)
No realised demand d(t), and no quantity from period t or later, is ever an
input.  The list is materialised by `feature_columns()` and asserted at build
time, so a leak cannot be introduced silently.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# NOTE: on this CPU, torch's 2-thread pool is pathologically slow for the tiny
# tensors used here (64 ms vs 0.46 ms per forward pass).  Single-threaded
# inference is the correct configuration and is what all timings report.
torch.set_num_threads(1)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FORBIDDEN_SUBSTRINGS = ("demand_wh", "next_", "cost", "reward", "done")


def feature_columns(params: dict):
    """Return (demand-lag column grid, dense feature columns)."""
    J, tau = params["J"], params["demand_history_len"]
    lag_cols = [[f"state_demand_lag{lag}_wh{j}" for j in range(J)]
                for lag in range(1, tau + 1)]
    dense_cols = (["state_factory_stock"]
                  + [f"state_wh_stock_{j}" for j in range(J)]
                  + ["timestep", "action_production"]
                  + [f"action_shipment_{j}" for j in range(J)])
    flat = [c for blk in lag_cols for c in blk] + dense_cols
    for c in flat:
        assert not any(s in c for s in FORBIDDEN_SUBSTRINGS), \
            f"feature '{c}' would leak post-decision information"
    return lag_cols, dense_cols


class CNNCostPredictor(nn.Module):
    """Dual-branch surrogate: Conv1d over the demand history + MLP over state/action."""

    def __init__(self, tau, J, n_dense, cnn_channels=32, dense_hidden=128, dropout=0.2):
        super().__init__()
        k = min(2, tau)
        self.cnn = nn.Sequential(
            nn.Conv1d(J, cnn_channels, kernel_size=k), nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels * 2, kernel_size=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.dense = nn.Sequential(
            nn.Linear(n_dense, dense_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dense_hidden, dense_hidden // 2), nn.ReLU())
        merge_in = cnn_channels * 2 + dense_hidden // 2
        self.head = nn.Sequential(
            nn.Linear(merge_in, dense_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dense_hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, demand_seq, dense):
        f1 = self.cnn(demand_seq.permute(0, 2, 1))
        f2 = self.dense(dense)
        return self.head(torch.cat([f1, f2], dim=1)).squeeze(1)


class Surrogate:
    """Trained predictor + its normalisation, with a batched scoring API."""

    def __init__(self, model, scaler, mu, sigma, params, target, history):
        self.model, self.scaler = model, scaler
        self.mu, self.sigma = mu, sigma
        self.params, self.target, self.history = params, target, history
        self.J = params["J"]
        self.tau = params["demand_history_len"]
        self.model.eval()

    @torch.no_grad()
    def score(self, demand_hist: np.ndarray, dense_raw: np.ndarray) -> np.ndarray:
        """demand_hist (N, tau, J); dense_raw (N, n_dense) -> predicted cost (N,)."""
        ds = torch.as_tensor(np.ascontiguousarray(demand_hist, dtype=np.float32))
        de = torch.as_tensor(np.ascontiguousarray(
            self.scaler.transform(dense_raw), dtype=np.float32))
        p = self.model(ds.to(DEVICE), de.to(DEVICE)).cpu().numpy()
        return p * self.sigma + self.mu


def build_arrays(df, params, target):
    lag_cols, dense_cols = feature_columns(params)
    demand_seq = np.stack([df[blk].to_numpy() for blk in lag_cols],
                          axis=1).astype(np.float32)          # (n, tau, J)
    dense = df[dense_cols].to_numpy().astype(np.float32)
    y = df[target].to_numpy().astype(np.float32)
    return demand_seq, dense, y


def train_surrogate(df, params, target="cost", epochs=60, batch_size=512,
                    lr=1e-3, weight_decay=1e-5, patience=8, seed=42,
                    val_frac=0.2, verbose=True):
    """Train with an EPISODE-LEVEL split (no step-level leakage across the split)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    df = df[df[target].notna()].reset_index(drop=True)
    eps = df["episode_id"].unique()
    rng.shuffle(eps)
    n_val = int(val_frac * len(eps))
    val_eps = set(eps[:n_val].tolist())
    is_val = df["episode_id"].isin(val_eps).to_numpy()

    demand_seq, dense, y = build_arrays(df, params, target)
    scaler = StandardScaler().fit(dense[~is_val])
    dense_s = scaler.transform(dense).astype(np.float32)
    mu = float(y[~is_val].mean())
    sigma = float(y[~is_val].std() + 1e-8)
    yn = (y - mu) / sigma

    tr = ~is_val
    loader = DataLoader(TensorDataset(torch.tensor(demand_seq[tr]),
                                      torch.tensor(dense_s[tr]),
                                      torch.tensor(yn[tr])),
                        batch_size=batch_size, shuffle=True)
    ds_va = torch.tensor(demand_seq[is_val]).to(DEVICE)
    de_va = torch.tensor(dense_s[is_val]).to(DEVICE)

    model = CNNCostPredictor(params["demand_history_len"], params["J"],
                             dense.shape[1]).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.MSELoss()

    best, best_state, bad = -np.inf, None, 0
    hist = {"train_loss": [], "val_r2": [], "val_mae": []}
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for a, b, c in loader:
            opt.zero_grad()
            loss = crit(model(a.to(DEVICE), b.to(DEVICE)), c.to(DEVICE))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(c)
        tot /= int(tr.sum())
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(ds_va, de_va).cpu().numpy() * sigma + mu
        r2 = float(r2_score(y[is_val], pv))
        mae = float(np.abs(pv - y[is_val]).mean())
        hist["train_loss"].append(tot)
        hist["val_r2"].append(r2)
        hist["val_mae"].append(mae)
        if r2 > best:
            best, bad = r2, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if verbose and (ep + 1) % 10 == 0:
            print(f"      epoch {ep+1:3d}  loss={tot:.4f}  valR2={r2:.4f}  MAE={mae:.3f}")
        if bad >= patience:
            if verbose:
                print(f"      early stop at epoch {ep+1}")
            break

    model.load_state_dict(best_state)
    hist["best_val_r2"] = best
    hist["epochs_run"] = len(hist["val_r2"])
    hist["n_train_rows"] = int(tr.sum())
    hist["n_val_rows"] = int(is_val.sum())
    hist["n_params"] = int(sum(p.numel() for p in model.parameters()))
    return Surrogate(model, scaler, mu, sigma, params, target, hist)
