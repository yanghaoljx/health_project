#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 GRU health_state 计算模型年龄和纵向衰老速度。

先运行 health_state_gru.py，再运行：
    python analyze_aging_trajectory.py
"""

import json
import os

import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT_DIR, "Dataset"))
OUT_DIR = os.environ.get("HEALTH_STATE_OUTPUT_DIR", os.path.join(DATA_DIR, "health_state_gru_no_age"))
STATE_NPY = os.path.join(OUT_DIR, "health_state_gru_all.npy")
META_CSV = os.path.join(OUT_DIR, "all_visit_metadata.csv")
SPEC_JSON = os.path.join(OUT_DIR, "model_spec.json")

RIDGE_ALPHA = 10.0
MIN_VISITS = 5
MIN_SPAN_YEARS = 5.0


def fit_ridge(x, y, alpha=RIDGE_ALPHA):
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    x = np.c_[x, np.ones(len(x))]
    eye = np.eye(x.shape[1])
    eye[-1, -1] = 0
    return np.linalg.solve(x.T @ x + alpha * eye, x.T @ y)


def predict_ridge(x, beta):
    return np.c_[x, np.ones(len(x))] @ beta


def fit_age_axis(h, sex, age, train):
    h = np.asarray(h, dtype="float64")
    mu = h[train].mean(axis=0)
    sd = h[train].std(axis=0)
    sd[sd < 1e-6] = 1
    z = (h - mu) / sd
    x = np.c_[z, sex]
    beta = fit_ridge(x[train], age[train])
    return predict_ridge(x, beta), {"mean": mu.tolist(), "std": sd.tolist(), "beta": beta.tolist()}


def slope(time, value):
    time = np.asarray(time, dtype="float64")
    value = np.asarray(value, dtype="float64")
    ok = np.isfinite(time) & np.isfinite(value)
    time, value = time[ok], value[ok]
    if len(time) < MIN_VISITS or np.ptp(time) < MIN_SPAN_YEARS:
        return np.nan
    centered = time - time.mean()
    return float((centered * (value - value.mean())).sum() / (centered ** 2).sum())


def main():
    states = np.load(STATE_NPY, mmap_mode="r")
    meta = pd.read_csv(META_CSV, low_memory=False)
    with open(SPEC_JSON, encoding="utf-8") as f:
        spec = json.load(f)

    meta["visit_date"] = pd.to_datetime(meta["visit_date"], errors="coerce")
    meta["age"] = pd.to_numeric(meta["age"], errors="coerce")
    meta["followup_year"] = pd.to_numeric(meta["followup_year"], errors="coerce")
    meta["sex_binary"] = meta["sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"]).astype(float)
    h = np.asarray(states[meta.patient_index, meta.visit_index], dtype="float32")
    age = meta["age"].to_numpy("float64")
    sex = meta["sex_binary"].to_numpy("float64")
    train = (meta["split"] == "train").to_numpy() & np.isfinite(age)
    # 年龄轴只用训练集每位患者的第一次体检建立，避免长期随访患者重复加权。
    baseline = ~meta.duplicated("patient_key", keep="first")
    calibration_train = train & baseline
    meta["baseline_visit"] = baseline

    model_age, calibration = fit_age_axis(h, sex, age, calibration_train)
    meta["model_age"] = model_age
    meta["age_gap"] = meta["model_age"] - meta["age"]
    meta["model_age_velocity"] = np.nan

    systems = spec["systems"]
    system_dim = int(spec["system_dimension"])
    system_scores = {}
    for i, system in enumerate(systems):
        start = i * system_dim
        stop = start + system_dim
        score, _ = fit_age_axis(h[:, start:stop], sex, age, calibration_train)
        system_scores[system] = score
        meta[f"{system}_model_age"] = score

    rows = []
    for patient_key, g in meta.groupby("patient_key", sort=False):
        g = g.sort_values("followup_year")
        row = {
            "patient_key": patient_key,
            "split": g["split"].iloc[0],
            "n_visits": len(g),
            "followup_years": g["followup_year"].max() - g["followup_year"].min(),
            "model_age_velocity": slope(g["followup_year"], g["model_age"]),
            "age_gap_velocity": slope(g["followup_year"], g["age_gap"]),
        }
        for system in systems:
            row[f"{system}_aging_velocity"] = slope(g["followup_year"], g[f"{system}_model_age"])
        rows.append(row)

    trajectory = pd.DataFrame(rows)
    eligible = (trajectory["n_visits"] >= MIN_VISITS) & (trajectory["followup_years"] >= MIN_SPAN_YEARS)
    reference = trajectory.loc[eligible & (trajectory["split"] == "train"), "age_gap_velocity"].dropna()
    rapid_cutoff = float(reference.quantile(0.90)) if len(reference) else np.nan
    slow_cutoff = float(reference.quantile(0.10)) if len(reference) else np.nan
    trajectory["aging_group"] = "insufficient_followup"
    trajectory.loc[eligible, "aging_group"] = "normal"
    trajectory.loc[eligible & (trajectory["age_gap_velocity"] >= rapid_cutoff), "aging_group"] = "accelerated"
    trajectory.loc[eligible & (trajectory["age_gap_velocity"] <= slow_cutoff), "aging_group"] = "slower"
    trajectory["rapid_aging"] = trajectory["aging_group"].eq("accelerated")
    trajectory["slower_aging"] = trajectory["aging_group"].eq("slower")

    def metrics(mask):
        err = model_age[mask] - age[mask]
        ok = np.isfinite(err)
        if not ok.any():
            return {"n": 0}
        y = age[mask][ok]
        p = model_age[mask][ok]
        return {
            "n": int(ok.sum()),
            "mae": float(np.abs(p - y).mean()),
            "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
            "correlation": float(np.corrcoef(p, y)[0, 1]),
        }

    metrics_out = {
        "calibration_method": "training patients' first visit only",
        "calibration_n": int(calibration_train.sum()),
        "train_baseline_age_calibration": metrics(calibration_train),
        "valid_baseline_age_calibration": metrics(
            (meta["split"] == "valid").to_numpy() & baseline & np.isfinite(age)
        ),
        "test_baseline_age_calibration": metrics(
            (meta["split"] == "test").to_numpy() & baseline & np.isfinite(age)
        ),
        "train_all_visits_age_calibration": metrics(train),
        "valid_all_visits_age_calibration": metrics(
            (meta["split"] == "valid").to_numpy() & np.isfinite(age)
        ),
        "test_all_visits_age_calibration": metrics(
            (meta["split"] == "test").to_numpy() & np.isfinite(age)
        ),
        "accelerated_cutoff_from_train": rapid_cutoff,
        "slower_cutoff_from_train": slow_cutoff,
        "minimum_visits": MIN_VISITS,
        "minimum_followup_years": MIN_SPAN_YEARS,
    }

    meta.to_csv(os.path.join(OUT_DIR, "visit_aging_scores.csv"), index=False, encoding="utf-8-sig")
    trajectory.to_csv(os.path.join(OUT_DIR, "patient_aging_trajectory.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT_DIR, "aging_calibration.json"), "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics_out, "calibration": calibration}, f, ensure_ascii=False, indent=2)

    print("visit scores:", len(meta))
    print("patient trajectories:", len(trajectory))
    print("eligible trajectories:", int(eligible.sum()))
    print(json.dumps(metrics_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
