"""Shared training loop, windowing, and metric helpers."""
from __future__ import annotations

import numpy as np
import torch

from .model import ClinicalFlow


def make_windows(seq: np.ndarray, K: int):
    """(T,d) sequence -> (hist (N,K,d), v (N,d)) autoregressive windows."""
    T = len(seq)
    hist, V = [], []
    for t in range(1, T):
        h = seq[max(0, t - K):t]
        if len(h) < K:
            h = np.vstack([np.zeros((K - len(h), seq.shape[1])), h])
        hist.append(h); V.append(seq[t])
    if not hist:
        return None
    return np.asarray(hist, np.float32), np.asarray(V, np.float32)


def train_flow(v_dim, data, tr, va, dev, cond_dim=0, head="flow",
               epochs=60, lr=1e-3, bs=2048, seed=0, verbose=False):
    """data: dict of tensors with keys hist,v[,cond]. tr/va: index tensors."""
    torch.manual_seed(seed)
    m = ClinicalFlow(v_dim, cond_dim=cond_dim, head=head).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    best, best_state = float("inf"), None

    def batches(idx, shuffle=True):
        if shuffle:
            idx = idx[torch.randperm(len(idx))]
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]
            yield {k: data[k][j].float().to(dev) for k in data}

    for ep in range(epochs):
        m.train()
        for b in batches(tr):
            loss = m.nll(b); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            va_nll = float(np.mean([float(m.nll(b)) for b in batches(va, shuffle=False)]))
        if va_nll < best:
            best = va_nll
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        if verbose and ep % 10 == 0:
            print(f"    [{head}] ep{ep} val-NLL {va_nll:.4f}")
    m.load_state_dict(best_state)
    return m, best


@torch.no_grad()
def per_row_nll(model, data, idx, dev, bs=4096):
    out = []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        b = {k: data[k][j].float().to(dev) for k in data}
        out.append((-model.log_prob(b)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def auroc(score, label):
    """score high -> positive(label=1). Mann-Whitney U AUROC."""
    score = np.asarray(score, float); label = np.asarray(label, float)
    ok = np.isfinite(score); score, label = score[ok], label[ok]
    if label.sum() == 0 or label.sum() == len(label):
        return float("nan")
    order = np.argsort(score); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    n1 = label.sum(); n0 = len(label) - n1
    return float((ranks[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])
