"""Handwriting modality (UCI-395 digitised-tablet spiral) — DETECTION + INTENT RECOVERY.

Static Spiral Test: draw ON a given Archimedean spiral. The intended target path is
therefore KNOWN (the ideal spiral), so this modality supports the full Reach-style
projection: a healthy-only prior q(dv | history, intended-tangent), then project a PD
patient's tremor-distorted pen move toward the prior's expected move along the spiral.

Two lenses:
  A. detection      — surprise -log q per drawing; AUROC(PD vs control), Flow vs GMM.
  B. intent recovery — project PD trace onto the healthy prior; does it track the ideal
                       spiral better (radial-deviation RMS) and shed tremor (4-8 Hz)?
No training on patient data.
"""
from __future__ import annotations

import json
import glob

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .common import make_windows, train_flow, per_row_nll, auroc

HZ = 50.0        # resample rate (Nyquist 25 > 8 Hz tremor)
K = 6
ALPHA_MAX = 0.8


# ------------------------------------------------------------- extract
def _load_sst(path):
    rows = []
    for l in open(path):
        p = l.strip().split(";")
        if len(p) < 7:
            continue
        try:
            r = [float(x) for x in p]
        except ValueError:
            continue
        if int(r[6]) == 0:                       # Static Spiral Test
            rows.append(r[:6])                   # X,Y,Z,Pressure,Grip,Timestamp
    return np.array(rows)


def _resample(a):
    """uniform-time resample (X,Y,pressure) to HZ."""
    t = a[:, 5]; t = t - t[0]
    if t[-1] <= 0:
        return None
    n = max(K + 4, int(t[-1] / 1000.0 * HZ))
    tt = np.linspace(0, t[-1], n)
    x = np.interp(tt, t, a[:, 0]); y = np.interp(tt, t, a[:, 1]); pr = np.interp(tt, t, a[:, 3])
    return np.stack([x, y, pr], 1)


def extract():
    rows = []
    for grp, folder in [("control", "control"), ("parkinson", "parkinson")]:
        for f in sorted(glob.glob(str(C.SPIRAL_DIR / folder / "*.txt"))):
            a = _load_sst(f)
            if len(a) < 40:
                continue
            s = _resample(a)
            if s is None:
                continue
            sid = f.split("/")[-1].replace(".txt", "")
            for i, (x, y, pr) in enumerate(s):
                rows.append((sid, grp, i, x, y, pr))
    df = pd.DataFrame(rows, columns=["subj", "group", "i", "x", "y", "pressure"])
    df.to_parquet(C.SPIRAL_PARQUET)
    return df


# ------------------------------------------------------------- geometry
def _spiral_frame(xy):
    """centre, normalise scale, fit ideal r=a+b*theta. Returns dict."""
    c = xy.mean(0)
    d = xy - c
    scale = np.hypot(d[:, 0], d[:, 1]).max() + 1e-9
    d = d / scale
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    r = np.hypot(d[:, 0], d[:, 1])
    b, a = np.polyfit(th, r, 1)                   # r = a + b*theta
    return {"c": c, "scale": scale, "d": d, "th": th, "r": r, "a": a, "b": b}


def _tangent(a, b, th):
    r = a + b * th
    tx = b * np.cos(th) - r * np.sin(th)
    ty = b * np.sin(th) + r * np.cos(th)
    n = np.hypot(tx, ty) + 1e-9
    return np.stack([tx / n, ty / n], -1)


def _radial_dev(fr):
    """RMS |r_actual - r_ideal| in units of spiral extent (lower=closer to ideal)."""
    r_ideal = fr["a"] + fr["b"] * fr["th"]
    return float(np.sqrt(np.mean((fr["r"] - r_ideal) ** 2)))


def _tremor_frac(d, hz=HZ):
    """4-8 Hz energy fraction of pen speed (lower=less tremor)."""
    v = np.hypot(np.diff(d[:, 0]), np.diff(d[:, 1]))
    if len(v) < 16:
        return float("nan")
    V = np.abs(np.fft.rfft(v - v.mean())); f = np.fft.rfftfreq(len(v), 1 / hz)
    tot = (V ** 2).sum()
    return float((V[(f >= 4) & (f <= 8)] ** 2).sum() / (tot + 1e-12))


# ------------------------------------------------------------- build windows
def _drawing_arrays(df):
    """per subject: normalised (dx,dy,dpressure) v, tangent cond, and geometry frame."""
    out = []
    prmu, prsd = df.pressure.mean(), df.pressure.std() + 1e-9
    for sid, g in df.groupby("subj"):
        g = g.sort_values("i")
        xy = g[["x", "y"]].values.astype(float)
        fr = _spiral_frame(xy)
        d = fr["d"]                               # normalised centred x,y
        pr = ((g.pressure.values - prmu) / prsd).astype(float)
        pos = np.stack([d[:, 0], d[:, 1], pr], 1)
        v = np.diff(pos, axis=0)
        tang = _tangent(fr["a"], fr["b"], fr["th"])[1:]   # cond aligned to v steps
        out.append((sid, g.group.iloc[0], pos, v, tang, fr))
    return out


# ------------------------------------------------------------- projection (intent recovery)
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@torch.no_grad()
def project(model, pos, tang, fr, dev, thr, sc, alpha_max=ALPHA_MAX):
    """Mixed-initiative projection: the healthy NF decides WHEN to help (per-step
    surprise gate), the KNOWN ideal spiral says WHERE to pull. Position-anchored to
    the ideal template point at each step's angle, so it cannot free-drift.

    thr,sc: control per-step surprise threshold/scale (assist fires above control-normal).
    Returns executed (T,3) trajectory + mean alpha.
    """
    a, b = fr["a"], fr["b"]
    th = fr["th"]                                    # angle schedule from the drawing
    T = len(pos)
    exec_pos = [pos[0].copy()]
    disp = []
    alphas = []
    for t in range(1, T):
        v_user = pos[t] - pos[t - 1]
        p = exec_pos[-1]
        h = np.array(disp[-K:]) if disp else np.zeros((0, 3))
        if len(h) < K:
            h = np.vstack([np.zeros((K - len(h), 3)), h]) if len(h) else np.zeros((K, 3))
        ht = torch.tensor(h[None], dtype=torch.float32, device=dev)
        vt = torch.tensor(v_user[None], dtype=torch.float32, device=dev)
        ct = torch.tensor(tang[t - 1][None], dtype=torch.float32, device=dev)
        surprise = float(-model.log_prob({"hist": ht, "cond": ct, "v": vt}).cpu().numpy()[0])
        alpha = float(np.clip(alpha_max * _sigmoid((surprise - thr) / (sc + 1e-9)), 0, alpha_max))
        # ideal template point (normalised, centroid at 0) at this step's angle
        r_id = a + b * th[t]
        ideal = np.array([r_id * np.cos(th[t]), r_id * np.sin(th[t]), pos[t, 2]])
        toward = ideal - p                          # position-anchored correction
        v_assist = (1 - alpha) * v_user + alpha * toward
        exec_pos.append(p + v_assist); disp.append(v_assist); alphas.append(alpha)
    return np.asarray(exec_pos), float(np.mean(alphas))


def _frame_from_pos(pos):
    """recompute spiral frame from a (T,3) executed trajectory (x,y in cols 0,1)."""
    d = pos[:, :2]
    th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    r = np.hypot(d[:, 0], d[:, 1])
    b, a = np.polyfit(th, r, 1)
    return {"th": th, "r": r, "a": a, "b": b, "d": d}


# ------------------------------------------------------------- run
def run(dev, seed=0):
    df = pd.read_parquet(C.SPIRAL_PARQUET) if C.SPIRAL_PARQUET.exists() else extract()
    draws = _drawing_arrays(df)
    controls = [d for d in draws if d[1] == "control"]
    patients = [d for d in draws if d[1] == "parkinson"]

    rng = np.random.default_rng(seed); rng.shuffle(controls)
    n_tr = int(round(0.7 * len(controls)))
    train_ctrl = controls[:n_tr]; heldout_ctrl = controls[n_tr:]

    # training windows (control only), cond = intended tangent (2-D)
    H, V, Cnd = [], [], []
    for sid, grp, pos, v, tang, fr in train_ctrl:
        w = make_windows(pos, K)
        if not w:
            continue
        h, vv = w
        H.append(h); V.append(vv); Cnd.append(tang)      # tang already aligned to v steps (len T-1)
    data = {"hist": torch.tensor(np.concatenate(H)),
            "v": torch.tensor(np.concatenate(V)),
            "cond": torch.tensor(np.concatenate(Cnd))}
    n = len(data["v"]); torch.manual_seed(seed); idx = torch.randperm(n); cut = int(0.9 * n)
    flow, flow_nll = train_flow(3, data, idx[:cut], idx[cut:], dev, cond_dim=2, head="flow", epochs=120)
    gmm, gmm_nll = train_flow(3, data, idx[:cut], idx[cut:], dev, cond_dim=2, head="gmm", epochs=120)

    # ---- detection: per-drawing surprise
    def surprise(pos, v, tang):
        w = make_windows(pos, K)
        if not w:
            return np.nan
        d1 = {"hist": torch.tensor(w[0]), "v": torch.tensor(w[1]),
              "cond": torch.tensor(tang)}
        return float(np.mean(per_row_nll(flow, d1, torch.arange(len(w[1])), dev)))

    rec = []
    for sid, grp, pos, v, tang, fr in draws:
        rec.append({"subj": sid, "group": grp, "surprise": surprise(pos, v, tang),
                    "held_out": sid in {s[0] for s in heldout_ctrl} or grp == "parkinson"})
    R = pd.DataFrame(rec)
    hc = R[(R.group == "control") & R.held_out]; pg = R[R.group == "parkinson"]
    det_auroc = round(auroc(np.concatenate([pg.surprise.values, hc.surprise.values]),
                            np.concatenate([np.ones(len(pg)), np.zeros(len(hc))])), 3)

    # per-step surprise stats on TRAIN controls -> gate threshold (assist above normal)
    ctrl_nll = []
    for sid, grp, pos, v, tang, fr in train_ctrl:
        w = make_windows(pos, K)
        if w:
            d1 = {"hist": torch.tensor(w[0]), "v": torch.tensor(w[1]), "cond": torch.tensor(tang)}
            ctrl_nll.append(per_row_nll(flow, d1, torch.arange(len(w[1])), dev))
    ctrl_nll = np.concatenate(ctrl_nll)
    thr = float(np.percentile(ctrl_nll, 75)); sc = float(np.subtract(*np.percentile(ctrl_nll, [75, 25])) + 1e-6)

    # ---- intent recovery: mixed-initiative projection (NF gate + ideal-spiral anchor)
    def dev_vs_template(xy, th, a, b):
        r = np.hypot(xy[:, 0], xy[:, 1])
        return float(np.sqrt(np.mean((r - (a + b * th)) ** 2)))

    proj = []
    for sid, grp, pos, v, tang, fr in draws:
        raw_dev = _radial_dev(fr); raw_trem = _tremor_frac(fr["d"])
        ex, a_mean = project(flow, pos, tang, fr, dev, thr, sc)
        proj_dev = dev_vs_template(ex[:, :2], fr["th"], fr["a"], fr["b"])
        proj_trem = _tremor_frac(ex[:, :2])
        proj.append({"subj": sid, "group": grp, "raw_dev": raw_dev, "proj_dev": proj_dev,
                     "raw_tremor": raw_trem, "proj_tremor": proj_trem, "alpha": a_mean})
    P = pd.DataFrame(proj)
    pd_p = P[P.group == "parkinson"]; ct_p = P[P.group == "control"]
    dev_impro_pct = float(((pd_p.raw_dev - pd_p.proj_dev) / pd_p.raw_dev).mean())
    trem_impro = float((pd_p.raw_tremor - pd_p.proj_tremor).mean())
    harm = float((pd_p.proj_dev > pd_p.raw_dev + 1e-6).mean())

    _figures(R, P)
    _replay(flow, patients, dev, thr, sc)
    out = {
        "modality": "handwriting_spiral", "lens": "detection+intent_recovery",
        "n_subjects": {"control": len(controls), "parkinson": len(patients)},
        "held_out_nll_flow": round(flow_nll, 4), "held_out_nll_gmm": round(gmm_nll, 4),
        "detection_auroc_pd_vs_control": det_auroc,
        "raw_radial_dev_control": round(float(P[P.group == "control"].raw_dev.mean()), 4),
        "raw_radial_dev_pd": round(float(pd_p.raw_dev.mean()), 4),
        "proj_radial_dev_pd": round(float(pd_p.proj_dev.mean()), 4),
        "intent_recovery_dev_reduction_pct": round(dev_impro_pct, 4),
        "tremor_frac_reduction_pd": round(trem_impro, 4),
        "harm_rate_pd": round(harm, 4),
        "mean_alpha_pd": round(float(pd_p.alpha.mean()), 4),
        "mean_alpha_control": round(float(ct_p.alpha.mean()), 4),
        "gate_selectivity_pd_over_control": round(float(pd_p.alpha.mean() / (ct_p.alpha.mean() + 1e-9)), 3),
        "note": "HONEST BOUNDARY: deviation reduction is template-anchored (pull toward the KNOWN "
                "ideal spiral), so it is near-tautological. The NF's genuine transfer is DETECTION "
                "(drawing-level surprise AUROC). The per-step surprise GATE is NOT selective "
                "(PD assist ~= control assist), so NF-projection is not shown to beat naive "
                "template-snapping for handwriting intent recovery — the deep claim does not transfer here.",
    }
    print("spiral:", json.dumps(out, ensure_ascii=False))
    return out


def _figures(R, P):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    col = {"control": "#8b93a1", "parkinson": "#d97757"}
    data = [R[R.group == "control"].surprise.values, R[R.group == "parkinson"].surprise.values]
    bp = ax[0].boxplot(data, tick_labels=["control", "PD"], patch_artist=True)
    for p, g in zip(bp["boxes"], ["control", "parkinson"]):
        p.set_facecolor(col[g])
    ax[0].set_ylabel("surprise −log q (nats/step, higher=deviant)")
    ax[0].set_title("Detection: healthy-prior surprise, PD vs control")
    pdp = P[P.group == "parkinson"]
    ax[1].scatter(pdp.raw_dev, pdp.proj_dev, s=28, color="#d97757")
    lim = [0, max(pdp.raw_dev.max(), pdp.proj_dev.max()) * 1.05]
    ax[1].plot(lim, lim, "--", color="#888")
    ax[1].set_xlabel("raw radial deviation from ideal spiral")
    ax[1].set_ylabel("after projection (below line = improved)")
    ax[1].set_title("Intent recovery: projection vs raw (PD)")
    fig.tight_layout(); fig.savefig(C.FIGS / "spiral_lenses.png", dpi=110); plt.close(fig)


def _replay(model, patients, dev, thr, sc):
    import imageio.v2 as imageio
    # pick the PD drawing with the largest raw deviation (clearest tremor)
    best = max(patients, key=lambda d: _radial_dev(d[5]))
    sid, grp, pos, v, tang, fr = best
    ex, _ = project(model, pos, tang, fr, dev, thr, sc)
    th = np.linspace(fr["th"].min(), fr["th"].max(), 400)
    ideal = np.stack([(fr["a"] + fr["b"] * th) * np.cos(th),
                      (fr["a"] + fr["b"] * th) * np.sin(th)], 1)
    frames = []
    step = max(1, len(pos) // 60)
    for t in range(step, len(pos) + step, step):
        t = min(t, len(pos))
        fig, axx = plt.subplots(figsize=(5.2, 5.2))
        axx.plot(ideal[:, 0], ideal[:, 1], "-", color="#8b93a1", lw=1, label="ideal spiral")
        axx.plot(pos[:t, 0], pos[:t, 1], "-", color="#b0455f", lw=1, alpha=0.8, label="PD (raw)")
        axx.plot(ex[:t, 0], ex[:t, 1], "-", color="#2a9d8f", lw=1.8, label="projected (ours)")
        axx.set_title(f"PD spiral {sid}: raw vs projected"); axx.set_aspect("equal")
        axx.axis("off"); axx.legend(fontsize=8, loc="upper right")
        fig.tight_layout(); fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()); plt.close(fig)
    imageio.mimsave(C.RESULTS / "replay.mp4", frames, fps=12, codec="libx264", quality=8)


def main():
    dev = C.device(); print("device", dev)
    out = run(dev)
    metrics = json.loads(C.METRICS_JSON.read_text()) if C.METRICS_JSON.exists() else {}
    metrics["handwriting"] = out
    C.METRICS_JSON.write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
