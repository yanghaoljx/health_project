#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""只运行一次：生成网页推理所需的数值标准化参数和均值Embedding。"""
import json
import os
import hashlib
import numpy as np
import pandas as pd
from health_state_gru import build_text, load_manifest

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
DATA = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT, "Dataset"))
MODEL_ROOT = os.environ.get("HEALTH_STATE_MODEL_DIR", os.path.join(ROOT, "models", "multimodal"))
OUT = os.path.join(MODEL_ROOT, "web_artifacts")
SPEC = os.path.join(MODEL_ROOT, "model_spec.json")
CSV = os.path.join(DATA, "patient_visit_wide.csv")
EMBED = os.path.join(DATA, "health_state_multisystem", "embedding_cache", "qwen3_embeddings.npy")
STATES = os.path.join(DATA, "health_state_gru_no_age", "health_state_gru_all.npy")
META = os.path.join(DATA, "health_state_gru_no_age", "all_visit_metadata.csv")
SEED = 20260722


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(SPEC, encoding="utf-8") as f:
        spec = json.load(f)
    features = spec["numeric_features"]

    df = pd.read_csv(CSV, low_memory=False)
    df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
    df = df.sort_values(["patient_key", "visit_date", "id_patient"]).reset_index(drop=True)
    patients = df[["patient_key"]].drop_duplicates().reset_index(drop=True)
    order = np.random.default_rng(SEED).permutation(len(patients))
    n_train = int(len(order) * .70)
    train_patients = set(patients.iloc[order[:n_train]].patient_key)
    numeric = df[features].apply(pd.to_numeric, errors="coerce").to_numpy("float32")
    train = numeric[df.patient_key.isin(train_patients).to_numpy()]
    mean = np.nanmean(train, axis=0)
    std = np.nanstd(train, axis=0)
    mean[~np.isfinite(mean)] = 0
    std[~np.isfinite(std) | (std < 1e-6)] = 1
    with open(os.path.join(OUT, "numeric_preprocess.json"), "w", encoding="utf-8") as f:
        json.dump({"features": features, "mean": mean.tolist(), "std": std.tolist()}, f, ensure_ascii=False, indent=2)

    embeddings = np.load(EMBED, mmap_mode="r")
    reports = build_text(df, spec["text_features"])
    manifest = load_manifest()
    report_ids = reports.map(lambda x: manifest[hashlib.sha256(str(x).encode("utf-8")).hexdigest()]).to_numpy()
    train_report_ids = np.unique(report_ids[df.patient_key.isin(train_patients).to_numpy()])
    text_mean = np.asarray(embeddings[train_report_ids].mean(axis=0), dtype="float32")
    np.save(os.path.join(OUT, "mean_report_embedding.npy"), text_mean)

    # 保存每个系统的年龄校准参数，网页只需加载几十KB。
    states = np.load(STATES, mmap_mode="r")
    meta = pd.read_csv(META, low_memory=False)
    baseline = ~meta.duplicated("patient_key", keep="first")
    train_baseline = baseline & meta["split"].eq("train").to_numpy()
    system_dim = int(spec["system_dimension"])
    system_cal = {}
    for i, system in enumerate(spec["systems"]):
        h = np.asarray(states[meta.loc[train_baseline, "patient_index"].to_numpy(), meta.loc[train_baseline, "visit_index"].to_numpy(), i * system_dim:(i + 1) * system_dim], dtype="float64")
        age = pd.to_numeric(meta.loc[train_baseline, "age"], errors="coerce").to_numpy("float64")
        sex = meta.loc[train_baseline, "sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"]).astype(float).to_numpy()
        mu, sd = h.mean(axis=0), h.std(axis=0)
        sd[sd < 1e-6] = 1
        z = (h - mu) / sd
        x = np.c_[z, sex, np.ones(len(h))]
        eye = np.eye(x.shape[1]); eye[-1, -1] = 0
        beta = np.linalg.solve(x.T @ x + 10.0 * eye, x.T @ age)
        system_cal[system] = {"mean": mu.tolist(), "std": sd.tolist(), "beta": beta.tolist()}
    with open(os.path.join(OUT, "system_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(system_cal, f, ensure_ascii=False, indent=2)
    print("saved:", OUT)


if __name__ == "__main__":
    main()
