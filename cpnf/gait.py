"""Gait modality (PhysioNet gaitndd) — DETECTION lens only.

No per-step goal exists for walking, so this modality tests exactly the honest
boundary in the plan: a healthy-only autoregressive stride prior q(v_t | history),
and SURPRISE = -log q as a deviation signal. We ask whether the healthy prior
separates each patient group (PD/HD/ALS) from controls (AUROC) and tracks clinical
severity (Spearman rho) — WITHOUT ever training on patient data.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .common import make_windows, train_flow, per_row_nll, auroc, spearman

# .ts columns (0-indexed): 1,2=L/R stride; 3,4=L/R swing s; 7,8=L/R stance s; 11=double-support s
FEATS = ["stride", "swing", "stance", "dsupport"]
K = 6
GROUPS = ["control", "park", "hunt", "als"]
DISEASE = {"park": "Parkinson", "hunt": "Huntington", "als": "ALS"}


def _read_ts(path):
    a = np.loadtxt(path)
    stride = a[:, [1, 2]].mean(1)
    swing = a[:, [3, 4]].mean(1)
    stance = a[:, [7, 8]].mean(1)
    ds = a[:, 11]
    x = np.stack([stride, swing, stance, ds], 1)
    # drop obvious outlier strides (sensor errors) beyond robust range
    med = np.median(x, 0); mad = np.median(np.abs(x - med), 0) + 1e-6
    ok = (np.abs(x - med) < 8 * mad).all(1)
    return x[ok]


def extract():
    d = C.GAIT_DIR
    desc = pd.read_csv(d / "subject-description.txt", sep="\t")
    desc.columns = [c.strip() for c in desc.columns]
    idcol = desc.columns[0]
    sev = {str(r[idcol]): float(r["Duration/Severity"]) for _, r in desc.iterrows()}
    rows = []
    for ts in sorted(d.glob("*.ts")):
        sid = ts.stem
        grp = "".join(ch for ch in sid if not ch.isdigit())
        if grp not in GROUPS:
            continue
        x = _read_ts(ts)
        for i, row in enumerate(x):
            rows.append((sid, grp, sev.get(sid, 0.0), i, *row))
    df = pd.DataFrame(rows, columns=["subj", "group", "severity", "stride_i", *FEATS])
    df.to_parquet(C.GAIT_PARQUET)
    return df


def _subject_seqs(df):
    for sid, g in df.groupby("subj"):
        g = g.sort_values("stride_i")
        yield sid, g["group"].iloc[0], float(g["severity"].iloc[0]), g[FEATS].values.astype(np.float32)


def run(dev, seed=0):
    df = pd.read_parquet(C.GAIT_PARQUET) if C.GAIT_PARQUET.exists() else extract()
    # normalise features by CONTROL statistics (healthy manifold reference)
    ctrl = df[df.group == "control"]
    mu = ctrl[FEATS].mean().values; sd = ctrl[FEATS].std().values + 1e-9
    subjects = list(_subject_seqs(df))

    # split controls: train prior on ~70% of control subjects, rest are held-out
    rng = np.random.default_rng(seed)
    ctrl_ids = [s for s in subjects if s[1] == "control"]
    rng.shuffle(ctrl_ids)
    n_tr = int(round(0.7 * len(ctrl_ids)))
    train_ids = set(s[0] for s in ctrl_ids[:n_tr])

    # build training windows (train controls only)
    tr_h, tr_v = [], []
    for sid, grp, sev, seq in subjects:
        if sid not in train_ids:
            continue
        w = make_windows((seq - mu) / sd, K)
        if w:
            tr_h.append(w[0]); tr_v.append(w[1])
    data = {"hist": torch.tensor(np.concatenate(tr_h)), "v": torch.tensor(np.concatenate(tr_v))}
    n = len(data["v"]); idx = torch.randperm(n)
    cut = int(0.9 * n)
    tr, va = idx[:cut], idx[cut:]

    flow, flow_nll = train_flow(len(FEATS), data, tr, va, dev, head="flow", epochs=80)
    gmm, gmm_nll = train_flow(len(FEATS), data, tr, va, dev, head="gmm", epochs=80)

    # per-subject surprise under the healthy Flow prior
    recs = []
    for sid, grp, sev, seq in subjects:
        w = make_windows((seq - mu) / sd, K)
        if not w:
            continue
        d1 = {"hist": torch.tensor(w[0]), "v": torch.tensor(w[1])}
        s = float(np.mean(per_row_nll(flow, d1, torch.arange(len(w[1])), dev)))
        recs.append({"subj": sid, "group": grp, "severity": sev, "surprise": s,
                     "held_out": sid not in train_ids})
    R = pd.DataFrame(recs)

    # detection AUROC: each patient group vs held-out controls
    hc = R[(R.group == "control") & R.held_out]
    det = {}
    for g in ["park", "hunt", "als"]:
        pg = R[R.group == g]
        sc = np.concatenate([pg.surprise.values, hc.surprise.values])
        lb = np.concatenate([np.ones(len(pg)), np.zeros(len(hc))])
        det[DISEASE[g]] = round(auroc(sc, lb), 3)
    allp = R[R.group != "control"]
    det["all_vs_control"] = round(auroc(
        np.concatenate([allp.surprise.values, hc.surprise.values]),
        np.concatenate([np.ones(len(allp)), np.zeros(len(hc))])), 3)

    # severity correlation within each patient group (severity encodes direction per group)
    sevrho = {}
    for g in ["park", "hunt", "als"]:
        pg = R[R.group == g]
        sevrho[DISEASE[g]] = round(spearman(pg.severity.values, pg.surprise.values), 3)

    _figure(R)
    out = {
        "modality": "gait", "lens": "detection",
        "n_subjects": {g: int((R.group == g).sum()) for g in GROUPS},
        "held_out_nll_flow": round(flow_nll, 4), "held_out_nll_gmm": round(gmm_nll, 4),
        "detection_auroc": det, "severity_rho": sevrho,
        "note": "no per-step goal -> intent-recovery/projection not applicable (detection-only)",
    }
    print("gait:", json.dumps(out, ensure_ascii=False))
    return out


def _figure(R):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    order = ["control", "park", "hunt", "als"]
    lab = {"control": "control", "park": "PD", "hunt": "HD", "als": "ALS"}
    col = {"control": "#8b93a1", "park": "#d97757", "hunt": "#4a7bb5", "als": "#2a9d8f"}
    data = [R[R.group == g].surprise.values for g in order]
    bp = ax[0].boxplot(data, tick_labels=[lab[g] for g in order], patch_artist=True)
    for p, g in zip(bp["boxes"], order):
        p.set_facecolor(col[g])
    ax[0].set_ylabel("surprise −log q (nats/stride, higher=more deviant)")
    ax[0].set_title("Healthy-prior surprise separates patient groups")
    for g in ["park", "hunt", "als"]:
        pg = R[R.group == g]
        ax[1].scatter(pg.severity, pg.surprise, s=22, color=col[g], label=lab[g], alpha=0.8)
    ax[1].set_xlabel("clinical severity/duration (per-group scale)")
    ax[1].set_ylabel("surprise −log q")
    ax[1].set_title("Surprise vs clinical severity"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(C.FIGS / "gait_detection.png", dpi=110); plt.close(fig)


def main():
    dev = C.device(); print("device", dev)
    out = run(dev)
    metrics = json.loads(C.METRICS_JSON.read_text()) if C.METRICS_JSON.exists() else {}
    metrics["gait"] = out
    C.METRICS_JSON.write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
