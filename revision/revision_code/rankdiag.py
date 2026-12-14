import numpy as np, pandas as pd, collections
from scipy import stats as sps
from common import *

def diag(sur, ppo, p, states, stage, tag, rng, exhaustive):
    env = SupplyChainEnv(p, seed=11); rows = []; pooled = []
    for st in states:
        env.factory_stock = st["factory"]; env.wh_stocks = st["wh"].copy(); env.t = st["t"]
        env.demand_history = collections.deque([h.copy() for h in st["hist"]], maxlen=env.tau)
        x = ppo.production(env._obs())
        smp = FeasibleSampler(env.headroom(), env.availability(x))
        full = smp.enumerate_all(cap=100000) if exhaustive else None
        cands = full if (full is not None and len(full) > 1) else np.unique(smp.sample(512, rng), axis=0)
        M = len(cands)
        if M < 2: continue
        true_c = stage.full_expected(env.t, np.full(M, env.factory_stock), np.repeat(env.wh_stocks[None], M, 0), np.full(M, x), cands)
        hist = np.stack(list(env.demand_history))[::-1].astype(np.float32)
        dense = np.concatenate([np.full((M, 1), env.factory_stock, np.float32), np.repeat(env.wh_stocks[None], M, 0).astype(np.float32),
                                np.full((M, 1), env.t, np.float32), np.full((M, 1), x, np.float32), cands.astype(np.float32)], 1)
        pred = sur.score(np.repeat(hist[None], M, 0), dense)
        srt = np.sort(true_c); best = srt[0]; worst = srt[-1]; tol = 1e-9
        pick = int(np.argmin(pred)); cp = true_c[pick]
        k5 = max(1, int(np.ceil(0.05 * M)))
        opt = int(np.argmin(true_c))
        dp_, dt_ = pred - pred.mean(), true_c - true_c.mean()
        pooled.append((dp_, dt_, pred, true_c))
        rows.append(dict(tag=tag, t=st["t"], M=M, spearman=sps.spearmanr(pred, true_c).statistic,
                         kendall=sps.kendalltau(pred, true_c).statistic,
                         top1=float(cp <= best + tol), top5pct=float(cp <= srt[k5 - 1] + tol), top10=float(cp <= srt[min(10, M) - 1] + tol),
                         regret=cp - best, norm_regret=(cp - best) / max(worst - best, 1e-9), regret_pct=100 * (cp - best) / max(best, 1e-9),
                         mae=np.abs(pred - true_c).mean(), mae_low=np.abs(pred[np.argsort(true_c)[:max(1, M // 10)]] - srt[:max(1, M // 10)]).mean(),
                         mae_centered=np.abs(dp_ - dt_).mean(),
                         bias_chosen=pred[pick] - cp, bias_pool=(pred - true_c).mean(),
                         ship_chosen=cands[pick].sum(), ship_opt=cands[opt].sum(),
                         ties_at_min=int((true_c <= best + tol).sum())))
    df = pd.DataFrame(rows)
    a = np.concatenate([q[0] for q in pooled]); b = np.concatenate([q[1] for q in pooled])
    pr = np.concatenate([q[2] for q in pooled]); tr = np.concatenate([q[3] for q in pooled])
    r2_centered = 1 - ((a - b) ** 2).sum() / (b ** 2).sum()
    r2_raw = 1 - ((pr - tr) ** 2).sum() / ((tr - tr.mean()) ** 2).sum()
    return df, r2_raw, r2_centered

def collect(pol, p, n_ep=40):
    return evaluate(pol, p, n_episodes=n_ep, warmup=0, collect_states=True)["states"]

