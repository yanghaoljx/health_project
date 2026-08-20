#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本机版多系统纵向 health_state 模型。

直接使用服务器已经生成的 Qwen embedding；本机不需要 vLLM。
运行：python health_state_gru.py
"""

import hashlib
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT_DIR, "Dataset"))
INPUT_CSV = os.path.join(DATA_DIR, "patient_visit_wide.csv")
SPEC_JSON = os.path.join(DATA_DIR, "health_state_multisystem", "health_state_spec.json")
EMBED_NPY = os.path.join(
    DATA_DIR, "health_state_multisystem", "embedding_cache", "qwen3_embeddings.npy"
)
MANIFEST_JSON = os.path.join(
    DATA_DIR, "health_state_multisystem", "embedding_cache", "qwen3_manifest.json"
)
# 去掉年龄作为GRU输入后的独立实验目录，避免混用旧模型。
OUTPUT_DIR = os.environ.get("HEALTH_STATE_OUTPUT_DIR", os.path.join(DATA_DIR, "health_state_gru_no_age"))

SEED = 20260722
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
TEXT_RAW_DIM = 2560
TEXT_DIM = 64
HIDDEN_DIM = 64
SYSTEM_DIM = 8


SYSTEM_RULES = {
    "metabolic": ["葡萄糖", "糖化", "甘油三酯", "胆固醇", "高密度脂蛋白", "低密度脂蛋白", "腰围", "体重", "BMI", "尿酸"],
    "cardiovascular": ["收缩压", "舒张压", "心率", "心电图", "动脉", "心脏"],
    "kidney": ["肌酐", "胱抑素", "尿素", "尿蛋白", "尿微量白蛋白", "肾", "肾脏"],
    "liver": ["丙氨酸", "天门冬氨酸", "谷氨", "GGT", "胆红素", "白蛋白", "总蛋白", "碱性磷酸酶", "肝", "肝脏"],
    "inflammation": ["C-反应蛋白", "CRP", "白细胞", "中性粒", "淋巴细胞", "炎症"],
    "hematology": ["血红蛋白", "红细胞", "血小板", "平均红细胞", "RBC", "MCV", "RDW"],
    "body_function": ["身高", "体重", "腰围", "臀围", "腰臀比", "骨密度", "T值"],
}


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def assign_system(feature):
    name = str(feature).lower()
    for system, words in SYSTEM_RULES.items():
        if any(word.lower() in name for word in words):
            return system
    return "general"


def load_manifest():
    with open(MANIFEST_JSON, encoding="utf-8") as f:
        raw = json.load(f)
    manifest = raw.get("manifest", raw)
    if isinstance(manifest, dict) and "manifest" in manifest:
        manifest = raw.get("manifest", {})
    return {
        str(k): int(v)
        for k, v in manifest.items()
        if isinstance(k, str) and len(k) == 64
    }


def build_text(df, text_features):
    values = df[text_features].fillna("").astype(str)

    def merge(row):
        return "；".join(
            f"{name}:{value}"
            for name, value in zip(text_features, row)
            if value not in ("", "nan", "None")
        )

    return values.apply(merge, axis=1)


def make_arrays(df, numeric_features, text_features, manifest):
    patients = df[["patient_key"]].drop_duplicates().reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(patients))
    n_train = int(len(order) * 0.70)
    n_valid = int(len(order) * 0.15)
    train_idx = order[:n_train]
    valid_idx = order[n_train:n_train + n_valid]
    test_idx = order[n_train + n_valid:]
    train_patients = set(patients.iloc[train_idx].patient_key)

    numeric = df[numeric_features].apply(pd.to_numeric, errors="coerce").to_numpy("float32")
    observed = np.isfinite(numeric).astype("float32")

    train_rows = df.patient_key.isin(train_patients).to_numpy()
    train_numeric = np.where(observed[train_rows] > 0, numeric[train_rows], np.nan)
    mean = np.nanmean(train_numeric, axis=0)
    std = np.nanstd(train_numeric, axis=0)
    mean[~np.isfinite(mean)] = 0
    std[~np.isfinite(std) | (std < 1e-6)] = 1
    numeric = np.where(np.isfinite(numeric), numeric, mean)
    numeric = np.clip((numeric - mean) / std, -10, 10).astype("float32")

    reports = build_text(df, text_features)
    report_ids = np.array(
        [manifest[hashlib.sha256(str(x).encode("utf-8")).hexdigest()] for x in reports],
        dtype="int64",
    )

    patient_code = pd.factorize(df.patient_key, sort=True)[0]
    visit_code = df.groupby("patient_key", sort=False).cumcount().to_numpy()
    n_patients = patient_code.max() + 1
    max_visits = visit_code.max() + 1
    n_features = len(numeric_features)

    x_values = np.zeros((n_patients, max_visits, n_features), dtype="float32")
    x_observed = np.zeros_like(x_values)
    x_reports = np.zeros((n_patients, max_visits), dtype="int64")
    x_sex = np.zeros((n_patients, max_visits, 1), dtype="float32")
    x_delta = np.zeros_like(x_sex)
    x_mask = np.zeros_like(x_sex)

    x_values[patient_code, visit_code] = numeric
    x_observed[patient_code, visit_code] = observed
    x_reports[patient_code, visit_code] = report_ids
    x_mask[patient_code, visit_code, 0] = 1

    sex = df.sex.astype(str).str.upper().isin(["男", "M", "MALE", "1"]).astype(float).to_numpy()
    followup = pd.to_numeric(df.followup_year, errors="coerce").fillna(0).to_numpy()
    x_sex[patient_code, visit_code, 0] = sex
    x_time = np.zeros_like(x_sex)
    x_time[patient_code, visit_code, 0] = followup
    x_delta[:, 1:, 0] = np.maximum(x_time[:, 1:, 0] - x_time[:, :-1, 0], 0) / 5
    x_delta[:, :, 0] = np.clip(x_delta[:, :, 0], 0, 4)

    # 年龄不进入GRU；年龄只在后续校准阶段使用。
    auxiliary = np.concatenate([x_sex, x_delta, x_mask], axis=-1)
    model_input = np.concatenate([x_values, x_observed, auxiliary], axis=-1)

    return {
        "x": model_input,
        "values": x_values,
        "observed": x_observed,
        "mask": x_mask,
        "report_ids": x_reports,
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
        "patients": patients,
        "mean": mean,
        "std": std,
    }


class MultiSystemGRU(nn.Module):
    def __init__(self, input_dim, numeric_features):
        super().__init__()
        self.systems = sorted({assign_system(x) for x in numeric_features})
        self.system_index = {
            system: [i for i, feature in enumerate(numeric_features) if assign_system(feature) == system]
            for system in self.systems
        }
        self.text_projector = nn.Sequential(
            nn.Linear(TEXT_RAW_DIM, TEXT_DIM), nn.LayerNorm(TEXT_DIM), nn.GELU()
        )
        self.input_encoder = nn.Sequential(
            nn.Linear(input_dim + TEXT_DIM, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.10)
        )
        self.gru = nn.GRU(128, HIDDEN_DIM, batch_first=True)
        self.system_heads = nn.ModuleDict({s: nn.Linear(HIDDEN_DIM, SYSTEM_DIM) for s in self.systems})
        self.value_heads = nn.ModuleDict({s: nn.Linear(SYSTEM_DIM, len(self.system_index[s])) for s in self.systems})
        self.next_state = nn.Linear(len(self.systems) * SYSTEM_DIM, len(self.systems) * SYSTEM_DIM)

    def forward(self, x, text_embedding):
        text = self.text_projector(text_embedding)
        h, _ = self.gru(self.input_encoder(torch.cat([x, text], dim=-1)))
        states = torch.cat([self.system_heads[s](h) for s in self.systems], dim=-1)
        next_values = {}
        offset = 0
        for system in self.systems:
            state = states[:, :, offset:offset + SYSTEM_DIM]
            next_values[system] = self.value_heads[system](state[:, :-1])
            offset += SYSTEM_DIM
        return states, self.next_state(states[:, :-1]), next_values


def masked_mse(pred, target, mask):
    return ((pred - target).pow(2) * mask).sum() / mask.sum().clamp_min(1)


def run_epoch(model, loader, embeddings, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses = []
    for xb, yb, mb, vb, rb in loader:
        ids = rb.numpy()
        text = torch.from_numpy(np.asarray(embeddings[ids])).to(device)
        xb, yb, mb, vb = [z.to(device) for z in (xb, yb, mb, vb)]
        states, next_state, next_values = model(xb, text)
        value_loss = 0.0
        for system in model.systems:
            idx = model.system_index[system]
            target = yb[:, 1:, idx]
            mask = mb[:, 1:, idx] * vb[:, 1:]
            value_loss = value_loss + masked_mse(next_values[system], target, mask)
        state_loss = (next_state - states[:, 1:].detach()).pow(2).mean()
        loss = value_loss + 0.1 * state_loss
        if training:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def main():
    seed_everything()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("device:", device)

    with open(SPEC_JSON, encoding="utf-8") as f:
        spec = json.load(f)
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
    df = df.sort_values(["patient_key", "visit_date", "id_patient"]).reset_index(drop=True)
    numeric_features = spec["numeric_features"]
    text_features = spec["text_features"]
    manifest = load_manifest()
    embeddings = np.load(EMBED_NPY, mmap_mode="r")
    if embeddings.shape != (len(manifest), TEXT_RAW_DIM):
        raise ValueError(f"embedding shape={embeddings.shape}, manifest={len(manifest)}，两者不一致")
    data = make_arrays(df, numeric_features, text_features, manifest)

    tensors = [torch.from_numpy(data[k]) for k in ("x", "values", "observed", "mask", "report_ids")]
    train_set = TensorDataset(*(x[data["train_idx"]] for x in tensors))
    valid_set = TensorDataset(*(x[data["valid_idx"]] for x in tensors))
    test_set = TensorDataset(*(x[data["test_idx"]] for x in tensors))
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, pin_memory=device.type == "cuda")
    valid_loader = DataLoader(valid_set, batch_size=BATCH_SIZE, shuffle=False)

    model = MultiSystemGRU(tensors[0].shape[-1], numeric_features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    checkpoint_path = os.path.join(OUTPUT_DIR, "gru_checkpoint.pt")
    best_path = os.path.join(OUTPUT_DIR, "multisystem_health_state_gru.pt")
    start_epoch = 1
    best_valid = float("inf")
    history = []
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_valid = ckpt["best_valid"]
        history = ckpt["history"]
        print(f"resume epoch={start_epoch}, best_valid={best_valid:.5f}")

    for epoch in range(start_epoch, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, embeddings, device, optimizer)
        valid_loss = run_epoch(model, valid_loader, embeddings, device)
        print(f"epoch={epoch:02d} train={train_loss:.4f} valid={valid_loss:.4f}")
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        torch.save({"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_valid": best_valid, "history": history}, checkpoint_path)
        if valid_loss < best_valid:
            best_valid = valid_loss
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()

    def extract_states(dataset):
        output = []
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
        with torch.no_grad():
            for xb, _, _, _, rb in loader:
                text = torch.from_numpy(np.asarray(embeddings[rb.numpy()])).to(device)
                output.append(model(xb.to(device), text)[0].cpu().numpy())
        return np.concatenate(output, axis=0).astype("float32")

    test_states = extract_states(test_set)
    all_states = extract_states(TensorDataset(*tensors))
    np.save(os.path.join(OUTPUT_DIR, "health_state_gru_test.npy"), test_states)
    np.save(os.path.join(OUTPUT_DIR, "health_state_gru_all.npy"), all_states)

    patient_code = pd.factorize(df.patient_key, sort=True)[0]
    visit_code = df.groupby("patient_key", sort=False).cumcount().to_numpy()
    split = np.full(len(data["patients"]), "test", dtype=object)
    split[data["train_idx"]] = "train"
    split[data["valid_idx"]] = "valid"
    visit_meta = df[["patient_key", "visit_date", "age", "sex", "visit_number", "followup_year"]].copy()
    visit_meta["patient_index"] = patient_code
    visit_meta["visit_index"] = visit_code
    visit_meta["split"] = split[patient_code]
    visit_meta.to_csv(os.path.join(OUTPUT_DIR, "all_visit_metadata.csv"), index=False, encoding="utf-8-sig")
    data["patients"].iloc[data["test_idx"]].to_csv(os.path.join(OUTPUT_DIR, "test_patient_index.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUTPUT_DIR, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUTPUT_DIR, "model_spec.json"), "w", encoding="utf-8") as f:
        json.dump({"systems": model.systems, "system_dimension": SYSTEM_DIM, "state_dimension": len(model.systems) * SYSTEM_DIM, "numeric_features": numeric_features, "text_features": text_features, "embedding_dimension": TEXT_RAW_DIM}, f, ensure_ascii=False, indent=2)
    print("systems:", model.systems)
    print("test health_state shape:", test_states.shape)
    print("all health_state shape:", all_states.shape)
    print("output:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
