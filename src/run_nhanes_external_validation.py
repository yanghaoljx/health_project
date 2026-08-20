#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用已训练的 numeric-only GRU 在 NHANES 2017–2018 上做外部校准。

NHANES没有与本项目等价的体检文本，因此这里只验证结构化数值分支的跨队列表现。
"""

import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.stats import spearmanr

import health_state_gru as base
from run_text_embedding_ablation import NumericOnlyGRU


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT, "Dataset"))
NHANES_DIR = os.path.join(DATA_DIR, "NHANES_2017_2018")
MODEL_DIR = os.environ.get("HEALTH_STATE_NUMERIC_MODEL_DIR", os.path.join(ROOT, "models", "numeric_only"))
PREPROCESS_JSON = os.environ.get("HEALTH_STATE_PREPROCESS_JSON", os.path.join(ROOT, "models", "multimodal", "web_artifacts", "numeric_preprocess.json"))
MODEL_SPEC = os.path.join(MODEL_DIR, "model_spec.json")
MODEL_WEIGHTS = os.path.join(MODEL_DIR, "multisystem_health_state_gru.pt")
CALIBRATION_JSON = os.path.join(MODEL_DIR, "aging_calibration.json")
MIN_MAPPED_FEATURE_COMPLETENESS = 0.70


FEATURE_MAP = {
    "AST/ALT": None,
    "RBC分布宽度CV": "RDW",
    "丙氨酸氨基转移酶": "ALT",
    "中性分叶核粒细胞百分率": "neutrophil_pct",
    "中性分叶核粒细胞绝对值": "neutrophil_abs",
    "乳酸脱氢酶": "LDH",
    "低密度脂蛋白": "ldl_mmol_l",
    "体重": "weight",
    "体重指数": "BMI",
    "单核细胞百分率": "monocyte_pct",
    "单核细胞绝对值": "monocyte_abs",
    "嗜碱性粒细胞百分率": "basophil_pct",
    "嗜碱细胞绝对值": "basophil_abs",
    "嗜酸性粒细胞百分率": "eosinophil_pct",
    "嗜酸细胞绝对值": "eosinophil_abs",
    "尿素": "BUN_mmol_l",
    "尿酸": "uric_acid_umol_l",
    "平均红细胞HGB含量": "MCH",
    "平均红细胞HGB浓度": "MCHC",
    "平均红细胞体积": "MCV",
    "心率": "heart_rate",
    "总胆红素": "total_bilirubin_umol_l",
    "总蛋白": "total_protein_g_l",
    "收缩压": "systolic_bp",
    "淋巴细胞百分率": "lymphocyte_pct",
    "淋巴细胞绝对值": "lymphocyte_abs",
    "球蛋白": "globulin_g_l",
    "白球比例": "albumin_globulin_ratio",
    "白细胞": "WBC",
    "白细胞计数": "WBC",
    "白蛋白": "albumin_g_l",
    "碱性磷酸酶": "ALP",
    "红细胞": "RBC",
    "红细胞压积": "haematocrit",
    "红细胞计数": "RBC",
    "肌酐": "creatinine_umol_l",
    "胆固醇": "total_cholesterol_mmol_l",
    "腰围": "waist",
    "腰臀比": "waist_hip_ratio",
    "臀围": "hip",
    "舒张压": "diastolic_bp",
    "葡萄糖": "glucose_mmol_l",
    "血小板计数": "platelets",
    "血红蛋白": "hemoglobin_g_l",
    "谷氨酰转肽酶": "GGT",
    "身高": "height",
    "门冬氨酸氨转移酶": "AST",
    "高密度脂蛋白": "hdl_mmol_l",
}


def predict_age(states, sex, calibration):
    mean = np.asarray(calibration["mean"], dtype="float64")
    std = np.maximum(np.asarray(calibration["std"], dtype="float64"), 1e-6)
    beta = np.asarray(calibration["beta"], dtype="float64")
    z = (states - mean) / std
    return np.c_[z, sex, np.ones(len(states))] @ beta


def main():
    df = pd.read_csv(os.path.join(NHANES_DIR, "nhanes_2017_2018_harmonized.csv"), low_memory=False)
    public_demo_n = int(pd.read_sas(os.path.join(NHANES_DIR, "raw", "DEMO_J.XPT"), format="xport")["SEQN"].nunique())
    spec = json.load(open(MODEL_SPEC, encoding="utf-8"))
    preprocess = json.load(open(PREPROCESS_JSON, encoding="utf-8"))
    calibration = json.load(open(CALIBRATION_JSON, encoding="utf-8"))["calibration"]
    features = spec["numeric_features"]
    train_mean = np.asarray(preprocess["mean"], dtype="float32")
    train_std = np.maximum(np.asarray(preprocess["std"], dtype="float32"), 1e-6)

    raw = np.full((len(df), len(features)), np.nan, dtype="float32")
    mapping_rows = []
    for j, feature in enumerate(features):
        source = FEATURE_MAP.get(feature)
        if feature == "AST/ALT":
            raw[:, j] = (df["AST"] / df["ALT"].replace(0, np.nan)).to_numpy("float32")
            source = "AST / ALT"
        elif source in df.columns:
            raw[:, j] = pd.to_numeric(df[source], errors="coerce").to_numpy("float32")
        mapping_rows.append({"model_feature": feature, "NHANES_source": source or "not available"})

    observed = np.isfinite(raw).astype("float32")
    mapped_idx = np.array([j for j, feature in enumerate(features)
                           if FEATURE_MAP.get(feature) is not None or feature == "AST/ALT"])
    min_mapped_n = int(np.ceil(MIN_MAPPED_FEATURE_COMPLETENESS * len(mapped_idx)))
    mapped_observed_n = observed[:, mapped_idx].sum(axis=1).astype(int)
    external_eligible = mapped_observed_n >= min_mapped_n
    filled = np.where(np.isfinite(raw), raw, train_mean)
    values = np.clip((filled - train_mean) / train_std, -10, 10).astype("float32")
    sex = df["sex"].eq("M").to_numpy("float32")[:, None]
    auxiliary = np.concatenate([sex, np.zeros_like(sex), np.ones_like(sex)], axis=1)
    x = np.concatenate([values, observed, auxiliary], axis=1)[:, None, :]

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model = NumericOnlyGRU(x.shape[-1], features).to(device)
    state = torch.load(MODEL_WEIGHTS, map_location=device)
    model.load_state_dict(state)
    model.eval()
    hidden = []
    with torch.inference_mode():
        for start in range(0, len(x), 512):
            batch = torch.from_numpy(x[start:start + 512]).to(device)
            hidden.append(model(batch)[0][:, 0].cpu().numpy())
    hidden = np.concatenate(hidden).astype("float32")
    model_age = predict_age(hidden, sex[:, 0], calibration)
    chronological = pd.to_numeric(df["age"], errors="coerce").to_numpy("float64")
    age_gap = model_age - chronological

    # 只作为“外部再校准”敏感性分析：每折仅用NHANES训练折估计截距/斜率，避免同一数据内评估。
    cv_pred = np.full(len(df), np.nan, dtype="float64")
    valid_rows = np.where(np.isfinite(model_age) & np.isfinite(chronological) & external_eligible)[0]
    for train_idx, test_idx in KFold(5, shuffle=True, random_state=base.SEED).split(valid_rows):
        tr = valid_rows[train_idx]
        te = valid_rows[test_idx]
        recal = Ridge(alpha=1.0).fit(model_age[tr, None], chronological[tr])
        cv_pred[te] = recal.predict(model_age[te, None])

    result = df[["SEQN", "age", "sex", "race_ethnicity", "survey_weight_mec", "survey_stratum", "survey_psu"]].copy()
    result["model_age_numeric_only"] = model_age
    result["age_gap_numeric_only"] = age_gap
    result["mapped_observed_n"] = mapped_observed_n
    result["mapped_observed_pct"] = mapped_observed_n / len(mapped_idx) * 100
    result["external_eligible"] = external_eligible
    result.to_csv(os.path.join(NHANES_DIR, "nhanes_model_age_external_validation.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(mapping_rows).to_csv(os.path.join(NHANES_DIR, "nhanes_model_feature_mapping.csv"), index=False, encoding="utf-8-sig")

    coverage = pd.DataFrame({
        "model_feature": features,
        "NHANES_source": [FEATURE_MAP.get(x) or ("AST / ALT" if x == "AST/ALT" else "not available") for x in features],
        "nonmissing_n": observed.sum(axis=0).astype(int),
        "nonmissing_pct": observed.mean(axis=0) * 100,
    })
    coverage.to_csv(os.path.join(NHANES_DIR, "nhanes_feature_coverage.csv"), index=False, encoding="utf-8-sig")

    # 外部一致性辅助分析：比较本队列与NHANES中“指标—年龄”相关方向。
    internal = pd.read_csv(base.INPUT_CSV, low_memory=False)
    internal["visit_date"] = pd.to_datetime(internal["visit_date"], errors="coerce")
    internal = internal.sort_values(["patient_key", "visit_date", "id_patient"]).drop_duplicates("patient_key")
    direction_rows = []
    for feature in features:
        source = FEATURE_MAP.get(feature)
        if feature == "AST/ALT":
            i_val = pd.to_numeric(internal.get("AST/ALT"), errors="coerce")
            n_val = pd.to_numeric(df["AST"], errors="coerce") / pd.to_numeric(df["ALT"], errors="coerce").replace(0, np.nan)
            source = "AST / ALT"
        elif source in df.columns and feature in internal.columns:
            i_val = pd.to_numeric(internal[feature], errors="coerce")
            n_val = pd.to_numeric(df[source], errors="coerce")
        else:
            continue
        i_age = pd.to_numeric(internal["age"], errors="coerce")
        n_age = chronological
        i_ok = i_val.notna() & i_age.notna()
        n_ok = np.isfinite(n_val.to_numpy()) & np.isfinite(n_age) & external_eligible
        if i_ok.sum() < 100 or n_ok.sum() < 100:
            continue
        i_rho, i_p = spearmanr(i_val[i_ok], i_age[i_ok])
        n_rho, n_p = spearmanr(n_val.to_numpy()[n_ok], n_age[n_ok])
        direction_rows.append({
            "model_feature": feature, "NHANES_source": source,
            "internal_n": int(i_ok.sum()), "NHANES_n": int(n_ok.sum()),
            "internal_age_rho": float(i_rho), "NHANES_age_rho": float(n_rho),
            "internal_p": float(i_p), "NHANES_p": float(n_p),
            "direction_concordant": bool(np.sign(i_rho) == np.sign(n_rho)),
        })
    direction = pd.DataFrame(direction_rows)
    direction.to_csv(os.path.join(NHANES_DIR, "nhanes_marker_age_correlations.csv"), index=False, encoding="utf-8-sig")

    ok = np.isfinite(model_age) & np.isfinite(chronological) & external_eligible
    slope, intercept = np.polyfit(chronological[ok], model_age[ok], 1)
    metrics = {
        "cycle": "2017-2018",
        "public_demo_n": public_demo_n,
        "adult_n": int(len(df)),
        "external_eligible_n": int(external_eligible.sum()),
        "exclusion_rule": f"Exclude adults with <{MIN_MAPPED_FEATURE_COMPLETENESS:.0%} of the {len(mapped_idx)} mappable model-feature entries observed; threshold={min_mapped_n} entries.",
        "minimum_mapped_features": min_mapped_n,
        "scored_n": int(ok.sum()),
        "mapped_feature_n": int(len(mapped_idx)),
        "total_model_feature_n": int(len(features)),
        "mean_absolute_error_years": float(np.abs(model_age[ok] - chronological[ok]).mean()),
        "pearson_correlation": float(np.corrcoef(model_age[ok], chronological[ok])[0, 1]),
        "calibration_slope": float(slope),
        "calibration_intercept": float(intercept),
        "mean_age_gap_years": float(age_gap[ok].mean()),
        "sd_age_gap_years": float(age_gap[ok].std()),
        "five_fold_recalibrated_mae_years": float(np.abs(cv_pred[ok] - chronological[ok]).mean()),
        "five_fold_recalibrated_correlation": float(np.corrcoef(cv_pred[ok], chronological[ok])[0, 1]),
        "marker_age_direction_concordant_n": int(direction["direction_concordant"].sum()) if len(direction) else 0,
        "marker_age_direction_compared_n": int(len(direction)),
        "marker_age_direction_concordance_pct": float(direction["direction_concordant"].mean() * 100) if len(direction) else None,
        "text_embedding_available": False,
        "interpretation": "Cross-sectional transportability of the numeric-only model; NHANES does not validate longitudinal age-gap velocity.",
    }
    with open(os.path.join(NHANES_DIR, "nhanes_external_validation_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
