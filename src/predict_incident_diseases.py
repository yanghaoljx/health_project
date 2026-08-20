#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用前5年衰老轨迹预测随后5年的新发临床表型。"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT_DIR, "Dataset"))
MODEL_DIR = os.environ.get("HEALTH_STATE_OUTPUT_DIR", os.path.join(DATA_DIR, "health_state_gru_no_age"))
WIDE_CSV = os.path.join(DATA_DIR, "patient_visit_wide.csv")
SCORES_CSV = os.path.join(MODEL_DIR, "visit_aging_scores.csv")
OUT_DIR = os.path.join(MODEL_DIR, "incident_disease_5y")

LANDMARK_YEAR = 5.0
OUTCOME_END_YEAR = 10.0
MIN_PRE_VISITS = 3
MIN_PRE_SPAN = 3.0
MIN_POST_VISITS = 2
BOOTSTRAPS = 500
SEED = 20260807

MARKERS = [
    "体重指数", "腰围", "收缩压", "舒张压", "葡萄糖", "糖化血红蛋白A1c",
    "低密度脂蛋白", "甘油三酯", "高密度脂蛋白", "丙氨酸氨基转移酶",
    "门冬氨酸氨转移酶", "谷氨酰转肽酶", "尿酸", "血红蛋白", "肌酐",
]

RANGES = {
    "体重指数": (10, 60),
    "腰围": (40, 200),
    "收缩压": (60, 260),
    "舒张压": (30, 160),
    "葡萄糖": (2, 30),
    "糖化血红蛋白A1c": (3, 20),
    "低密度脂蛋白": (0.1, 15),
    "甘油三酯": (0.1, 30),
    "高密度脂蛋白": (0.1, 5),
    "丙氨酸氨基转移酶": (1, 1000),
    "门冬氨酸氨转移酶": (1, 1000),
    "谷氨酰转肽酶": (1, 2000),
    "尿酸": (50, 1200),
    "血红蛋白": (50, 250),
    "肌酐": (10, 1000),
}

CLINICAL_FEATURES = {
    "hypertension": ["体重指数", "腰围", "收缩压", "舒张压", "葡萄糖", "低密度脂蛋白"],
    "diabetes": [
        "体重指数", "腰围", "葡萄糖", "糖化血红蛋白A1c",
        "收缩压", "低密度脂蛋白", "甘油三酯", "高密度脂蛋白",
    ],
    "fatty_liver": [
        "体重指数", "腰围", "葡萄糖", "低密度脂蛋白", "甘油三酯",
        "高密度脂蛋白", "丙氨酸氨基转移酶", "门冬氨酸氨转移酶",
        "谷氨酰转肽酶", "尿酸",
    ],
    "dyslipidemia": ["体重指数", "腰围", "葡萄糖", "低密度脂蛋白", "甘油三酯", "高密度脂蛋白"],
    "hyperuricemia": ["体重指数", "腰围", "尿酸", "肌酐", "葡萄糖", "收缩压"],
    "anemia": ["血红蛋白", "体重指数", "肌酐", "葡萄糖"],
    "ckd": ["肌酐", "尿酸", "收缩压", "葡萄糖", "血红蛋白"],
    "metabolic_syndrome": ["体重指数", "腰围", "收缩压", "舒张压", "葡萄糖", "甘油三酯", "高密度脂蛋白"],
}


def load_visits():
    wide_columns = [
        "patient_key", "visit_date", "现病史", "肝", "吸烟", "饮酒",
        "甘油三脂", *MARKERS,
    ]
    wide = pd.read_csv(WIDE_CSV, usecols=wide_columns, low_memory=False)
    scores = pd.read_csv(
        SCORES_CSV,
        usecols=["patient_key", "visit_date", "age", "sex", "followup_year", "split", "age_gap"],
        low_memory=False,
    )
    for frame in (wide, scores):
        frame["visit_date"] = pd.to_datetime(frame["visit_date"], errors="coerce")

    if wide.duplicated(["patient_key", "visit_date"]).any():
        raise ValueError("patient_visit_wide.csv 存在重复 patient_key + visit_date")
    if scores.duplicated(["patient_key", "visit_date"]).any():
        raise ValueError("visit_aging_scores.csv 存在重复 patient_key + visit_date")

    data = scores.merge(wide, on=["patient_key", "visit_date"], how="inner", validate="one_to_one")
    if len(data) != len(scores):
        raise ValueError(f"访视未完整匹配: scores={len(scores)}, matched={len(data)}")

    data["甘油三酯"] = pd.to_numeric(data["甘油三酯"], errors="coerce").fillna(
        pd.to_numeric(data["甘油三脂"], errors="coerce")
    )
    for name, (low, high) in RANGES.items():
        value = pd.to_numeric(data[name], errors="coerce")
        data[name] = value.where(value.between(low, high))
    data["followup_year"] = pd.to_numeric(data["followup_year"], errors="coerce")
    data["age_gap"] = pd.to_numeric(data["age_gap"], errors="coerce")
    return data.sort_values(["patient_key", "followup_year"])


def slope_by_patient(data, column):
    x = data[["patient_key", "followup_year", column]].dropna()
    x = x.rename(columns={"followup_year": "t", column: "y"})
    x["t2"], x["ty"] = x.t * x.t, x.t * x.y
    g = x.groupby("patient_key").agg(
        n=("y", "size"), st=("t", "sum"), sy=("y", "sum"),
        st2=("t2", "sum"), sty=("ty", "sum"),
    )
    denominator = g.n * g.st2 - g.st**2
    return ((g.n * g.sty - g.st * g.sy) / denominator).where((g.n >= 2) & (denominator > 0))


def any_text(data, mask, column, pattern, negative_pattern=None):
    text = data[column].fillna("").astype(str)
    positive = text.str.contains(pattern, regex=True)
    if negative_pattern:
        positive &= ~text.str.contains(negative_pattern, regex=True)
    return positive[mask].groupby(data.loc[mask, "patient_key"]).any()


def count_flag(data, mask, flag):
    return flag[mask].groupby(data.loc[mask, "patient_key"]).sum()


def add_outcome(cohort, name, pre_history, post_history, pre_objective=None, post_objective=None):
    pre_positive = pre_history.reindex(cohort.index, fill_value=False)
    post_positive = post_history.reindex(cohort.index, fill_value=False)
    if pre_objective is not None:
        pre_positive |= pre_objective.reindex(cohort.index, fill_value=0) >= 2
        post_positive |= post_objective.reindex(cohort.index, fill_value=0) >= 2
    cohort[f"at_risk_{name}"] = ~pre_positive
    cohort[name] = np.where(~pre_positive, post_positive.astype(int), np.nan)


def egfr(data):
    scr = data["肌酐"] / 88.4
    age = pd.to_numeric(data["age"], errors="coerce")
    male = data["sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"])
    kappa = np.where(male, 0.9, 0.7)
    alpha = np.where(male, -0.302, -0.241)
    value = 142 * np.minimum(scr / kappa, 1) ** alpha
    value *= np.maximum(scr / kappa, 1) ** -1.2
    value *= 0.9938 ** age
    value *= np.where(male, 1.0, 1.012)
    return pd.Series(value, index=data.index)


def make_landmark_cohort(data):
    pre = data.followup_year.between(0, LANDMARK_YEAR, inclusive="both")
    post = data.followup_year.gt(LANDMARK_YEAR) & data.followup_year.le(OUTCOME_END_YEAR)

    visits = data.groupby("patient_key").agg(
        split=("split", "first"),
        max_followup=("followup_year", "max"),
    )
    visits["n_pre"] = data.loc[pre].groupby("patient_key").size()
    visits["n_post"] = data.loc[post].groupby("patient_key").size()
    visits["pre_span"] = data.loc[pre].groupby("patient_key").followup_year.agg(np.ptp)
    eligible = (
        visits.n_pre.ge(MIN_PRE_VISITS)
        & visits.pre_span.ge(MIN_PRE_SPAN)
        & visits.n_post.ge(MIN_POST_VISITS)
        & visits.max_followup.ge(OUTCOME_END_YEAR)
    )
    cohort = visits.loc[eligible].copy()

    exposure = data.loc[pre & data.patient_key.isin(cohort.index)].copy()
    last = exposure.groupby("patient_key")[["age", "age_gap", *MARKERS]].last()
    cohort["landmark_age"] = pd.to_numeric(last.age, errors="coerce")
    cohort["landmark_age_gap"] = last.age_gap
    cohort["age_gap_velocity"] = slope_by_patient(exposure, "age_gap")
    cohort["male"] = (
        exposure.groupby("patient_key").sex.first().astype(str).str.upper().isin(["男", "M", "MALE", "1"])
    ).astype(int)

    for marker in MARKERS:
        cohort[f"{marker}_last"] = last[marker]
        cohort[f"{marker}_slope"] = slope_by_patient(exposure, marker)

    cohort["smoking"] = (
        exposure["吸烟"].fillna("").astype(str).ne("")
        & ~exposure["吸烟"].fillna("").astype(str).isin(["无", "无特殊"])
    ).groupby(exposure.patient_key).any().astype(int)
    cohort["drinking"] = (
        exposure["饮酒"].fillna("").astype(str).ne("")
        & ~exposure["饮酒"].fillna("").astype(str).isin(["无", "无特殊"])
    ).groupby(exposure.patient_key).any().astype(int)

    hypertension_history_pre = any_text(data, pre, "现病史", "高血压")
    hypertension_history_post = any_text(data, post, "现病史", "高血压")
    high_bp = data["收缩压"].ge(140) | data["舒张压"].ge(90)
    add_outcome(
        cohort, "hypertension", hypertension_history_pre, hypertension_history_post,
        count_flag(data, pre, high_bp), count_flag(data, post, high_bp),
    )

    diabetes_history_pre = any_text(data, pre, "现病史", "糖尿病")
    diabetes_history_post = any_text(data, post, "现病史", "糖尿病")
    high_glucose = data["葡萄糖"].ge(7.0) | data["糖化血红蛋白A1c"].ge(6.5)
    add_outcome(
        cohort, "diabetes", diabetes_history_pre, diabetes_history_post,
        count_flag(data, pre, high_glucose), count_flag(data, post, high_glucose),
    )

    fatty_pre = any_text(data, pre, "肝", "脂肪肝", "无脂肪肝|未见.{0,8}脂肪肝")
    fatty_post = any_text(data, post, "肝", "脂肪肝", "无脂肪肝|未见.{0,8}脂肪肝")
    add_outcome(cohort, "fatty_liver", fatty_pre, fatty_post)

    dyslipidemia_history_pre = any_text(data, pre, "现病史", "高脂血症|血脂异常")
    dyslipidemia_history_post = any_text(data, post, "现病史", "高脂血症|血脂异常")
    dyslipidemia = data["低密度脂蛋白"].ge(4.1) | data["甘油三酯"].ge(2.3)
    add_outcome(
        cohort, "dyslipidemia", dyslipidemia_history_pre, dyslipidemia_history_post,
        count_flag(data, pre, dyslipidemia), count_flag(data, post, dyslipidemia),
    )

    hyperuricemia = np.where(
        data["sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"]),
        data["尿酸"].ge(420), data["尿酸"].ge(360),
    )
    hyperuricemia = pd.Series(hyperuricemia, index=data.index).fillna(False)
    gout_history_pre = any_text(data, pre, "现病史", "痛风|高尿酸")
    gout_history_post = any_text(data, post, "现病史", "痛风|高尿酸")
    add_outcome(
        cohort, "hyperuricemia", gout_history_pre, gout_history_post,
        count_flag(data, pre, hyperuricemia), count_flag(data, post, hyperuricemia),
    )

    anemia = np.where(
        data["sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"]),
        data["血红蛋白"].lt(130), data["血红蛋白"].lt(120),
    )
    anemia = pd.Series(anemia, index=data.index).fillna(False)
    anemia_history_pre = any_text(data, pre, "现病史", "贫血")
    anemia_history_post = any_text(data, post, "现病史", "贫血")
    add_outcome(
        cohort, "anemia", anemia_history_pre, anemia_history_post,
        count_flag(data, pre, anemia), count_flag(data, post, anemia),
    )

    kidney_function = egfr(data).lt(60)
    kidney_history_pre = any_text(data, pre, "现病史", "肾病|肾功能")
    kidney_history_post = any_text(data, post, "现病史", "肾病|肾功能")
    add_outcome(
        cohort, "ckd", kidney_history_pre, kidney_history_post,
        count_flag(data, pre, kidney_function), count_flag(data, post, kidney_function),
    )

    male = data["sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"])
    metabolic_components = pd.DataFrame({
        "waist": np.where(male, data["腰围"].ge(90), data["腰围"].ge(85)),
        "triglycerides": data["甘油三酯"].ge(1.7),
        "low_hdl": np.where(male, data["高密度脂蛋白"].lt(1.04), data["高密度脂蛋白"].lt(1.29)),
        "blood_pressure": data["收缩压"].ge(130) | data["舒张压"].ge(85),
        "glucose": data["葡萄糖"].ge(6.1),
    }, index=data.index).sum(axis=1).ge(3)
    metabolic_history_pre = any_text(data, pre, "现病史", "代谢综合征")
    metabolic_history_post = any_text(data, post, "现病史", "代谢综合征")
    add_outcome(
        cohort, "metabolic_syndrome", metabolic_history_pre, metabolic_history_post,
        count_flag(data, pre, metabolic_components), count_flag(data, post, metabolic_components),
    )
    return cohort.reset_index()


def predictors_for(outcome):
    clinical = ["landmark_age", "male", "smoking", "drinking", "n_pre", "pre_span"]
    for marker in CLINICAL_FEATURES[outcome]:
        clinical += [f"{marker}_last", f"{marker}_slope"]
    return {
        "clinical": clinical,
        "clinical_plus_age_gap": clinical + ["landmark_age_gap"],
        "clinical_plus_velocity": clinical + ["landmark_age_gap", "age_gap_velocity"],
    }


def model(c):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def bootstrap_metrics(y, predictions, seed):
    rng = np.random.default_rng(seed)
    values = {name: {"auc": [], "ap": [], "brier": []} for name in predictions}
    deltas = {"velocity_vs_clinical": [], "velocity_vs_age_gap": []}
    for _ in range(BOOTSTRAPS):
        index = rng.integers(0, len(y), len(y))
        if np.unique(y[index]).size < 2:
            continue
        auc = {}
        for name, prediction in predictions.items():
            p = prediction[index]
            auc[name] = roc_auc_score(y[index], p)
            values[name]["auc"].append(auc[name])
            values[name]["ap"].append(average_precision_score(y[index], p))
            values[name]["brier"].append(brier_score_loss(y[index], p))
        deltas["velocity_vs_clinical"].append(auc["clinical_plus_velocity"] - auc["clinical"])
        deltas["velocity_vs_age_gap"].append(
            auc["clinical_plus_velocity"] - auc["clinical_plus_age_gap"]
        )
    return values, deltas


def fit_outcome(cohort, outcome, seed):
    data = cohort.loc[cohort[f"at_risk_{outcome}"]].copy()
    train, valid, test = [data.loc[data.split.eq(x)] for x in ("train", "valid", "test")]
    y_train = train[outcome].astype(int).to_numpy()
    y_valid = valid[outcome].astype(int).to_numpy()
    y_test = test[outcome].astype(int).to_numpy()
    predictions, rows = {}, []

    for name, columns in predictors_for(outcome).items():
        best_c, best_auc = None, -np.inf
        for c in (0.01, 0.1, 1.0, 10.0):
            fitted = model(c).fit(train[columns], y_train)
            auc = roc_auc_score(y_valid, fitted.predict_proba(valid[columns])[:, 1])
            if auc > best_auc:
                best_c, best_auc = c, auc

        discovery = pd.concat([train, valid], ignore_index=True)
        y_discovery = discovery[outcome].astype(int).to_numpy()
        fitted = model(best_c).fit(discovery[columns], y_discovery)
        predictions[name] = fitted.predict_proba(test[columns])[:, 1]
        rows.append({
            "outcome": outcome,
            "model": name,
            "train_n": len(train),
            "valid_n": len(valid),
            "test_n": len(test),
            "test_events": int(y_test.sum()),
            "test_prevalence": float(y_test.mean()),
            "selected_C": best_c,
            "valid_auc": best_auc,
            "test_auc": roc_auc_score(y_test, predictions[name]),
            "test_average_precision": average_precision_score(y_test, predictions[name]),
            "test_brier": brier_score_loss(y_test, predictions[name]),
        })

    bootstrap, deltas = bootstrap_metrics(y_test, predictions, seed)
    for row in rows:
        samples = bootstrap[row["model"]]
        for metric, values in samples.items():
            row[f"test_{metric}_ci_low"], row[f"test_{metric}_ci_high"] = np.percentile(
                values, [2.5, 97.5]
            )

    increments = []
    for comparison, values in deltas.items():
        increments.append({
            "outcome": outcome,
            "comparison": comparison,
            "delta_test_auc": float(np.mean(values)),
            "ci_low": float(np.percentile(values, 2.5)),
            "ci_high": float(np.percentile(values, 97.5)),
        })

    prediction_table = test[["patient_key", outcome]].copy()
    for name, prediction in predictions.items():
        prediction_table[f"p_{name}"] = prediction
    prediction_table.insert(0, "outcome_name", outcome)
    return rows, increments, prediction_table


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    visits = load_visits()
    cohort = make_landmark_cohort(visits)
    cohort.to_csv(os.path.join(OUT_DIR, "landmark_cohort.csv"), index=False, encoding="utf-8-sig")

    all_metrics, all_increments, all_predictions = [], [], []
    for seed_offset, outcome in enumerate(CLINICAL_FEATURES):
        metrics, increments, predictions = fit_outcome(cohort, outcome, SEED + seed_offset)
        all_metrics.extend(metrics)
        all_increments.extend(increments)
        all_predictions.append(predictions)

    metrics = pd.DataFrame(all_metrics)
    increments = pd.DataFrame(all_increments)
    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics.to_csv(os.path.join(OUT_DIR, "prediction_metrics.csv"), index=False, encoding="utf-8-sig")
    increments.to_csv(os.path.join(OUT_DIR, "incremental_value.csv"), index=False, encoding="utf-8-sig")
    predictions.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "landmark_year": LANDMARK_YEAR,
        "outcome_end_year": OUTCOME_END_YEAR,
        "eligible_people": len(cohort),
        "outcomes": {
            outcome: {
                split: {
                    "at_risk": int(cohort.loc[cohort.split.eq(split), f"at_risk_{outcome}"].sum()),
                    "events": int(cohort.loc[
                        cohort.split.eq(split) & cohort[f"at_risk_{outcome}"], outcome
                    ].sum()),
                }
                for split in ("train", "valid", "test")
            }
            for outcome in CLINICAL_FEATURES
        },
    }
    with open(os.path.join(OUT_DIR, "cohort_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(metrics[["outcome", "model", "test_auc", "test_auc_ci_low", "test_auc_ci_high"]].to_string(index=False))
    print(increments.to_string(index=False))
    print("output:", OUT_DIR)


if __name__ == "__main__":
    main()
