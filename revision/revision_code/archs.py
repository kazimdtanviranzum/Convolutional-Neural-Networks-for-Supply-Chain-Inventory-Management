"""Architecture ablation: the convolutional branch replaced by an MLP, by a GRU,
or removed (no demand history).  Training is identical to scim.models."""
import numpy as np, torch, torch.nn as nn, torch.optim as optim
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from scim.models import Surrogate, build_arrays, CNNCostPredictor
torch.set_num_threads(1)

class Head(nn.Module):
    def __init__(self, n_dense, hist_dim, dense_hidden=128, dropout=0.2):
        super().__init__()
        self.dense = nn.Sequential(nn.Linear(n_dense, dense_hidden), nn.ReLU(), nn.Dropout(dropout),
                                   nn.Linear(dense_hidden, dense_hidden // 2), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(hist_dim + dense_hidden // 2, dense_hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(dense_hidden, 64), nn.ReLU(), nn.Linear(64, 1))

class MLPHist(Head):
    def __init__(self, tau, J, n_dense):
        super().__init__(n_dense, 64)
        self.hist = nn.Sequential(nn.Flatten(), nn.Linear(tau * J, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU())
    def forward(self, ds, de):
        return self.head(torch.cat([self.hist(ds), self.dense(de)], 1)).squeeze(1)

class GRUHist(Head):
    def __init__(self, tau, J, n_dense):
        super().__init__(n_dense, 64)
        self.gru = nn.GRU(J, 64, batch_first=True)
    def forward(self, ds, de):
        _, h = self.gru(torch.flip(ds, dims=[1]))   # oldest lag first
        return self.head(torch.cat([h[-1], self.dense(de)], 1)).squeeze(1)

class NoHist(Head):
    def __init__(self, tau, J, n_dense):
        super().__init__(n_dense, 0)
    def forward(self, ds, de):
        return self.head(self.dense(de)).squeeze(1)

MODELS = dict(cnn=CNNCostPredictor, mlp=MLPHist, gru=GRUHist, nohist=NoHist)

def train(df, params, kind, target="cost", epochs=60, batch_size=512, lr=1e-3, weight_decay=1e-5, patience=8, seed=42, val_frac=0.2):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    df = df[df[target].notna()].reset_index(drop=True)
    eps = df["episode_id"].unique(); rng.shuffle(eps)
    val_eps = set(eps[: int(val_frac * len(eps))].tolist()); is_val = df["episode_id"].isin(val_eps).to_numpy()
    ds, de, y = build_arrays(df, params, target)
    scaler = StandardScaler().fit(de[~is_val]); de_s = scaler.transform(de).astype(np.float32)
    mu = float(y[~is_val].mean()); sigma = float(y[~is_val].std() + 1e-8); yn = (y - mu) / sigma
    tr = ~is_val
    loader = DataLoader(TensorDataset(torch.tensor(ds[tr]), torch.tensor(de_s[tr]), torch.tensor(yn[tr])), batch_size=batch_size, shuffle=True)
    dva, eva = torch.tensor(ds[is_val]), torch.tensor(de_s[is_val])
    model = MODELS[kind](params["demand_history_len"], params["J"], de.shape[1])
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs); crit = nn.MSELoss()
    best, best_state, bad = -np.inf, None, 0; hist = {"train_loss": [], "val_r2": []}
    for ep in range(epochs):
        model.train(); tot = 0.0
        for a, b, c in loader:
            opt.zero_grad(); loss = crit(model(a, b), c); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += float(loss) * len(c)
        sched.step(); model.eval()
        with torch.no_grad():
            pv = model(dva, eva).numpy() * sigma + mu
        r2 = float(r2_score(y[is_val], pv)); hist["train_loss"].append(tot / int(tr.sum())); hist["val_r2"].append(r2)
        if r2 > best:
            best, bad = r2, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= patience: break
    model.load_state_dict(best_state)
    hist["best_val_r2"] = best; hist["epochs_run"] = len(hist["val_r2"]); hist["n_params"] = int(sum(p.numel() for p in model.parameters()))
    return Surrogate(model, scaler, mu, sigma, params, target, hist)
