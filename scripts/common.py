# -*- coding: utf-8 -*-
"""Shared helpers: data loading, feature sets, the detection-window term, metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

CAT = ["land_use", "sampling", "quant", "continent"]
NUM_SITE = ["log_vol", "rain_mm", "add_days", "log_area", "lat", "lon", "abs_lat",
            "sample_year", "qc_field_blank", "qc_lab_blank", "qc_recovery"]
WIN = ["log_x1", "log_x2"]
D_REF = (1.0, 5000.0)       # reference size domain (um)


def load(main=True):
    """main=True drops the 12 records that duplicate another study (see audit_flag)."""
    d = pd.read_csv(ROOT / "data" / "processed" / "durum_clean.csv")
    if main:
        d = d[d["in_main"]].reset_index(drop=True)
    d["log_x1"] = np.log10(d["x1_um"])
    d["log_x2"] = np.log10(d["x2_um"])
    d["log_vol"] = np.log10(d["vol_L"])
    d["log_area"] = np.log10(d["area_km2"])
    d["abs_lat"] = d["lat"].abs()
    return d


def log10_window(alpha, x1, x2, ref=D_REF):
    """log10 of the fraction of a power-law size spectrum n(x) ~ x^-alpha (ref domain) seen in [x1, x2]."""
    x1 = np.asarray(x1, float); x2 = np.asarray(x2, float)
    a = np.asarray(alpha, float)
    e = 1.0 - a
    e = np.where(np.abs(e) < 1e-6, 1e-6, e)
    return np.log10((x2 ** e - x1 ** e) / (ref[1] ** e - ref[0] ** e))


def metrics(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return dict(R2=r2_score(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                MAE=float(mean_absolute_error(y, p)),
                within10x=float(np.mean(np.abs(y - p) <= 1.0)),
                within3x=float(np.mean(np.abs(y - p) <= np.log10(3))))
