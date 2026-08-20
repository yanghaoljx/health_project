#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""定位快/慢衰老患者，并分析基线因素关联。

先运行：
    python analyze_aging_trajectory.py
再运行：
    python analyze_aging_factors.py
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT_DIR, "Dataset"))
OUT_DIR = os.environ.get("HEALTH_STATE_OUTPUT_DIR", os.path.join(DATA_DIR, "health_state_gru_no_age"))
WIDE_CSV = os.path.join(DATA_DIR, "patient_visit_wide.csv")
TRAJECTORY_CSV = os.path.join(OUT_DIR, "patient_aging_trajectory.csv")
SPEC_JSON = os.path.join(OUT_DIR, "model_spec.json")

MIN_TRAIN_PREVALENCE = 0.05
MAX_TRAIN_MISSING = 0.50


def spearman(x, y):
    try:
        from scipy.stats import spearmanr
        r, p = spearmanr(x, y, nan_policy="omit")
        return float(r), float(p)
    except Exception:
        x = pd.Series(x).rank().to_numpy()
        y = pd.Series(y).rank().to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        return float(np.corrcoef(x[ok], y[ok])[0, 1]), np.nan


def main():
    with open(SPEC_JSON, encoding="utf-8") as f:
        spec = json.load(f)
    trajectory = pd.read_csv(TRAJECTORY_CSV, low_memory=False)
    df = pd.read_csv(WIDE_CSV, low_memory=False)
    df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
    df = df.sort_values(["patient_key", "visit_date", "id_patient"])

    # 兼容旧版 trajectory 文件：旧文件可能没有 aging_group。
    if "aging_group" not in trajectory.columns:
        eligible = (
            (trajectory["n_visits"] >= 5)
            & (trajectory["followup_years"] >= 5)
        )
        reference = trajectory.loc[
            eligible
            & (trajectory["split"] == "train"),
            "age_gap_velocity",
        ].dropna()
        rapid_cutoff = reference.quantile(0.90)
        slower_cutoff = reference.quantile(0.10)
        trajectory["aging_group"] = "insufficient_followup"
        trajectory.loc[eligible, "aging_group"] = "normal"
        trajectory.loc[
            eligible & (trajectory["age_gap_velocity"] >= rapid_cutoff),
            "aging_group",
        ] = "accelerated"
        trajectory.loc[
            eligible & (trajectory["age_gap_velocity"] <= slower_cutoff),
            "aging_group",
        ] = "slower"
        print("检测到旧版 trajectory，已自动补充分组")

    baseline = df.drop_duplicates("patient_key", keep="first").copy()

    groups = trajectory[["patient_key", "split", "aging_group", "n_visits", "followup_years", "age_gap_velocity"]]
    patients = baseline.merge(groups, on="patient_key", how="inner")
    patients = patients[patients["aging_group"].isin(["accelerated", "slower", "normal"])].copy()
    patients.to_csv(os.path.join(OUT_DIR, "patient_aging_groups.csv"), index=False, encoding="utf-8-sig")

    numeric_features = [x for x in spec["numeric_features"] if x in baseline.columns]
    text_features = [x for x in spec["text_features"] if x in baseline.columns]
    train_patients = patients[patients["split"] == "train"]
    factor_columns = {}
    factor_types = {}

    for feature in numeric_features:
        values = pd.to_numeric(patients[feature], errors="coerce")
        train_values = pd.to_numeric(train_patients[feature], errors="coerce")
        if train_values.notna().mean() >= 1 - MAX_TRAIN_MISSING and train_values.nunique(dropna=True) > 1:
            factor_columns[feature] = values
            factor_types[feature] = "baseline_numeric"

    for feature in text_features:
        present = patients[feature].fillna("").astype(str).str.strip().isin(["", "nan", "None"])
        present = (~present).astype(float)
        prevalence = present[patients["split"] == "train"].mean()
        if MIN_TRAIN_PREVALENCE <= prevalence <= 1 - MIN_TRAIN_PREVALENCE:
            factor_columns[f"{feature}__present"] = present
            factor_types[f"{feature}__present"] = "baseline_text_present"

    # 仅作为调整变量，不作为主要医学因素解释。
    factor_columns["baseline_age"] = pd.to_numeric(patients["age"], errors="coerce")
    factor_types["baseline_age"] = "adjustment"
    factor_columns["sex_binary"] = patients["sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"]).astype(float)
    factor_types["sex_binary"] = "adjustment"
    x = pd.DataFrame(factor_columns, index=patients.index)
    y_velocity = pd.to_numeric(patients["age_gap_velocity"], errors="coerce")

    train_all = (patients["split"] == "train") & y_velocity.notna()
    valid_all = (patients["split"] == "valid") & y_velocity.notna()
    test_all = (patients["split"] == "test") & y_velocity.notna()
    discovery_all = patients["split"].isin(["train", "valid"]) & y_velocity.notna()
    train_extreme = train_all & patients["aging_group"].isin(["accelerated", "slower"])
    test_extreme = (patients["split"] == "test") & patients["aging_group"].isin(["accelerated", "slower"])

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train_all = scaler.fit_transform(imputer.fit_transform(x.loc[train_all]))
    x_all = scaler.transform(imputer.transform(x))

    associations = []
    for i, feature in enumerate(x.columns):
        values = x.loc[train_all, feature].to_numpy(dtype="float64")
        outcome = y_velocity.loc[train_all].to_numpy(dtype="float64")
        ok = np.isfinite(values) & np.isfinite(outcome)
        rho, p = spearman(values[ok], outcome[ok]) if ok.sum() > 10 else (np.nan, np.nan)
        test_values = x.loc[test_all, feature].to_numpy(dtype="float64")
        test_outcome = y_velocity.loc[test_all].to_numpy(dtype="float64")
        test_ok = np.isfinite(test_values) & np.isfinite(test_outcome)
        test_rho, test_p = spearman(test_values[test_ok], test_outcome[test_ok]) if test_ok.sum() > 10 else (np.nan, np.nan)
        valid_values = x.loc[valid_all, feature].to_numpy(dtype="float64")
        valid_outcome = y_velocity.loc[valid_all].to_numpy(dtype="float64")
        valid_ok = np.isfinite(valid_values) & np.isfinite(valid_outcome)
        valid_rho, valid_p = spearman(valid_values[valid_ok], valid_outcome[valid_ok]) if valid_ok.sum() > 10 else (np.nan, np.nan)
        discovery_values = x.loc[discovery_all, feature].to_numpy(dtype="float64")
        discovery_outcome = y_velocity.loc[discovery_all].to_numpy(dtype="float64")
        discovery_ok = np.isfinite(discovery_values) & np.isfinite(discovery_outcome)
        discovery_rho, discovery_p = spearman(discovery_values[discovery_ok], discovery_outcome[discovery_ok]) if discovery_ok.sum() > 10 else (np.nan, np.nan)
        associations.append({
            "factor": feature,
            "factor_type": factor_types[feature],
            "train_n": int(ok.sum()),
            "spearman_rho": rho,
            "spearman_p": p,
            "test_n": int(test_ok.sum()),
            "test_spearman_rho": test_rho,
            "test_spearman_p": test_p,
            "valid_n": int(valid_ok.sum()),
            "valid_spearman_rho": valid_rho,
            "valid_spearman_p": valid_p,
            "discovery_n": int(discovery_ok.sum()),
            "discovery_spearman_rho": discovery_rho,
            "discovery_spearman_p": discovery_p,
        })

    if train_extreme.sum() > 10 and test_extreme.sum() > 10:
        y_train = (patients.loc[train_extreme, "aging_group"] == "accelerated").astype(int)
        y_test = (patients.loc[test_extreme, "aging_group"] == "accelerated").astype(int)
        model = LogisticRegression(
            penalty="l1", solver="liblinear", class_weight="balanced", C=0.3, max_iter=500
        )
        model.fit(x_all[train_extreme], y_train)
        test_prob = model.predict_proba(x_all[test_extreme])[:, 1]
        auc = float(roc_auc_score(y_test, test_prob)) if y_test.nunique() == 2 else np.nan
        coefficients = model.coef_[0]
    else:
        auc = np.nan
        coefficients = np.zeros(x.shape[1])

    for row, coef in zip(associations, coefficients):
        row["logistic_coefficient"] = float(coef)
        row["odds_ratio_per_sd"] = float(np.exp(coef))
        row["selected_by_l1"] = bool(abs(coef) > 1e-8)

    result = pd.DataFrame(associations)
    result["abs_logistic_coefficient"] = result["logistic_coefficient"].abs()
    result = result.sort_values(["selected_by_l1", "abs_logistic_coefficient"], ascending=[False, False])
    result.to_csv(os.path.join(OUT_DIR, "aging_factor_associations.csv"), index=False, encoding="utf-8-sig")

    metrics = {
        "train_total": int(train_all.sum()),
        "train_extreme": int(train_extreme.sum()),
        "test_extreme": int(test_extreme.sum()),
        "test_accelerated_vs_slower_auc": auc,
        "factor_count": len(result),
        "interpretation": "associations, not causal effects",
    }
    with open(os.path.join(OUT_DIR, "aging_factor_model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("患者分组:", os.path.join(OUT_DIR, "patient_aging_groups.csv"))
    print("因素结果:", os.path.join(OUT_DIR, "aging_factor_associations.csv"))


if __name__ == "__main__":
    main()
