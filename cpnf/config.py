"""Paths + dataset locations for ClinicalPrior-NF."""
from __future__ import annotations

from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
PROC = BASE / "data" / "processed"
RESULTS = BASE / "results"
FIGS = RESULTS / "figures"
for _d in (RAW, PROC, RESULTS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)

# gait — PhysioNet Gait in Neurodegenerative Disease Database (open)
GAIT_DIR = RAW / "gait-in-neurodegenerative-disease-database-1.0.0"
GAIT_PARQUET = PROC / "gait.parquet"

# handwriting — UCI 395 spiral drawings on a digitised tablet (CC-BY-4.0)
SPIRAL_DIR = RAW / "spiral" / "hw_dataset"
SPIRAL_PARQUET = PROC / "spiral.parquet"

METRICS_JSON = RESULTS / "metrics.json"


def device():
    import torch
    return ("mps" if torch.backends.mps.is_available()
            else "cuda" if torch.cuda.is_available() else "cpu")
