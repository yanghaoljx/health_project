#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen文本embedding消融：同一GRU、同一患者划分、只移除文本模态。"""

import json
import os
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import health_state_gru as base


NUMERIC_OUT = os.path.join(base.DATA_DIR, "health_state_gru_numeric_only")
ABLA_OUT = os.path.join(NUMERIC_OUT, "ablation")
EPOCHS = base.EPOCHS


def seed_everything():
    random.seed(base.SEED)
    np.random.seed(base.SEED)
    torch.manual_seed(base.SEED)


class NumericOnlyGRU(nn.Module):
    def __init__(self, input_dim, numeric_features):
        super().__init__()
        self.systems = sorted({base.assign_system(x) for x in numeric_features})
        self.system_index = {
            s: [i for i, feature in enumerate(numeric_features) if base.assign_system(feature) == s]
            for s in self.systems
        }
        self.input_encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.10)
        )
        self.gru = nn.GRU(128, base.HIDDEN_DIM, batch_first=True)
        self.system_heads = nn.ModuleDict({s: nn.Linear(base.HIDDEN_DIM, base.SYSTEM_DIM) for s in self.systems})
        self.value_heads = nn.ModuleDict({s: nn.Linear(base.SYSTEM_DIM, len(self.system_index[s])) for s in self.systems})
        self.next_state = nn.Linear(len(self.systems) * base.SYSTEM_DIM, len(self.systems) * base.SYSTEM_DIM)

    def forward(self, x, _text=None):
        h, _ = self.gru(self.input_encoder(x))
        states = torch.cat([self.system_heads[s](h) for s in self.systems], dim=-1)
        next_values, offset = {}, 0
        for system in self.systems:
            state = states[:, :, offset:offset + base.SYSTEM_DIM]
            next_values[system] = self.value_heads[system](state[:, :-1])
            offset += base.SYSTEM_DIM
        return states, self.next_state(states[:, :-1]), next_values


def loss_from_output(model, xb, yb, mb, vb):
    states, next_state, next_values = model(xb)
    value_loss = 0.0
    for system in model.systems:
        idx = model.system_index[system]
        value_loss += base.masked_mse(
            next_values[system], yb[:, 1:, idx], mb[:, 1:, idx] * vb[:, 1:]
        )
    state_loss = (next_state - states[:, 1:].detach()).pow(2).mean()
    return value_loss + 0.1 * state_loss


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    losses = []
    for xb, yb, mb, vb, _ in loader:
        xb, yb, mb, vb = [x.to(device) for x in (xb, yb, mb, vb)]
        loss = loss_from_output(model, xb, yb, mb, vb)
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


def extract_states(model, dataset, device):
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _, _, _, _ in DataLoader(dataset, batch_size=base.BATCH_SIZE, shuffle=False):
            out.append(model(xb.to(device))[0].cpu().numpy())
    return np.concatenate(out).astype("float32")


def make_datasets(df, numeric_features, text_features, manifest):
    # 该函数复用原始预处理与患者划分；report_ids只作为占位，不进入numeric-only模型。
    data = base.make_arrays(df, numeric_features, text_features, manifest)
    tensors = [torch.from_numpy(data[k]) for k in ("x", "values", "observed", "mask", "report_ids")]
    sets = {
        "train": TensorDataset(*(x[data["train_idx"]] for x in tensors)),
        "valid": TensorDataset(*(x[data["valid_idx"]] for x in tensors)),
        "test": TensorDataset(*(x[data["test_idx"]] for x in tensors)),
        "all": TensorDataset(*tensors),
    }
    return data, tensors, sets


def write_metadata(df, data, out_dir):
    patient_code = pd.factorize(df.patient_key, sort=True)[0]
    visit_code = df.groupby("patient_key", sort=False).cumcount().to_numpy()
    split = np.full(len(data["patients"]), "test", dtype=object)
    split[data["train_idx"]] = "train"
    split[data["valid_idx"]] = "valid"
    meta = df[["patient_key", "visit_date", "age", "sex", "visit_number", "followup_year"]].copy()
    meta["patient_index"] = patient_code
    meta["visit_index"] = visit_code
    meta["split"] = split[patient_code]
    meta.to_csv(os.path.join(out_dir, "all_visit_metadata.csv"), index=False, encoding="utf-8-sig")


def run_model(df, spec, device):
    os.makedirs(NUMERIC_OUT, exist_ok=True)
    numeric_features = spec["numeric_features"]
    manifest = base.load_manifest()
    data, tensors, sets = make_datasets(df, numeric_features, spec["text_features"], manifest)
    loaders = {
        name: DataLoader(ds, batch_size=base.BATCH_SIZE, shuffle=name == "train")
        for name, ds in sets.items() if name != "all"
    }

    model = NumericOnlyGRU(tensors[0].shape[-1], numeric_features).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.LEARNING_RATE, weight_decay=1e-4)
    history, best_valid, best_state = [], float("inf"), None
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, loaders["train"], device, optimizer)
        valid_loss = run_epoch(model, loaders["valid"], device)
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})
        if valid_loss < best_valid:
            best_valid = valid_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"numeric-only epoch={epoch:02d} train={train_loss:.4f} valid={valid_loss:.4f}")

    model.load_state_dict(best_state)
    test_loss = run_epoch(model, loaders["test"], device)
    states = extract_states(model, sets["all"], device)
    np.save(os.path.join(NUMERIC_OUT, "health_state_gru_all.npy"), states)
    write_metadata(df, data, NUMERIC_OUT)
    torch.save(model.state_dict(), os.path.join(NUMERIC_OUT, "multisystem_health_state_gru.pt"))
    with open(os.path.join(NUMERIC_OUT, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(os.path.join(NUMERIC_OUT, "model_spec.json"), "w", encoding="utf-8") as f:
        json.dump({"systems": model.systems, "system_dimension": base.SYSTEM_DIM,
                   "state_dimension": len(model.systems) * base.SYSTEM_DIM,
                   "numeric_features": numeric_features, "text_features": [],
                   "embedding_dimension": 0}, f, ensure_ascii=False, indent=2)
    return data, sets, float(best_valid), float(test_loss)


def evaluate_text_model(df, spec, device):
    # 只评估已有Qwen embedding模型，不重新训练、不重新生成embedding。
    manifest = base.load_manifest()
    data, tensors, sets = make_datasets(df, spec["numeric_features"], spec["text_features"], manifest)
    embeddings = np.load(base.EMBED_NPY, mmap_mode="r")
    model = base.MultiSystemGRU(tensors[0].shape[-1], spec["numeric_features"]).to(device)
    state = torch.load(os.path.join(base.OUTPUT_DIR, "multisystem_health_state_gru.pt"),
                       map_location=device, weights_only=True)
    model.load_state_dict(state)
    loader = DataLoader(sets["test"], batch_size=base.BATCH_SIZE, shuffle=False)
    model.eval()
    losses = []
    with torch.no_grad():
        for xb, yb, mb, vb, rb in loader:
            xb, yb, mb, vb = [x.to(device) for x in (xb, yb, mb, vb)]
            text = torch.from_numpy(np.asarray(embeddings[rb.numpy()])).to(device)
            states, next_state, next_values = model(xb, text)
            value_loss = 0.0
            for system in model.systems:
                idx = model.system_index[system]
                value_loss += base.masked_mse(next_values[system], yb[:, 1:, idx], mb[:, 1:, idx] * vb[:, 1:])
            losses.append(float((value_loss + 0.1 * (next_state - states[:, 1:].detach()).pow(2).mean()).cpu()))
    return data, sets, float(np.mean(losses))


def age_metrics(out_dir):
    with open(os.path.join(out_dir, "aging_calibration.json"), encoding="utf-8") as f:
        return json.load(f)["metrics"]


def run_trajectory(out_dir):
    import analyze_aging_trajectory as trajectory
    trajectory.OUT_DIR = out_dir
    trajectory.STATE_NPY = os.path.join(out_dir, "health_state_gru_all.npy")
    trajectory.META_CSV = os.path.join(out_dir, "all_visit_metadata.csv")
    trajectory.SPEC_JSON = os.path.join(out_dir, "model_spec.json")
    trajectory.main()


def run_outcomes(scores_path, out_dir):
    import predict_incident_diseases as outcome
    outcome.SCORES_CSV = scores_path
    outcome.OUT_DIR = out_dir
    outcome.predictors_for = lambda name: {
        "clinical": ["landmark_age", "male", "smoking", "drinking", "体重指数_last", "腰围_last"],
        "clinical_plus_age_gap": ["landmark_age", "male", "smoking", "drinking", "体重指数_last", "腰围_last", "landmark_age_gap"],
        "clinical_plus_velocity": ["landmark_age", "male", "smoking", "drinking", "体重指数_last", "腰围_last", "landmark_age_gap", "age_gap_velocity"],
    }
    # 使用与主分析完全相同的结局定义、患者划分和bootstrap流程。
    outcome.main()


def main():
    seed_everything()
    os.makedirs(ABLA_OUT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    with open(base.SPEC_JSON, encoding="utf-8") as f:
        spec = json.load(f)
    df = pd.read_csv(base.INPUT_CSV, low_memory=False)
    df["visit_date"] = pd.to_datetime(df["visit_date"], errors="coerce")
    df = df.sort_values(["patient_key", "visit_date", "id_patient"]).reset_index(drop=True)

    _, _, numeric_valid, numeric_test = run_model(df, spec, device)
    _, _, text_test = evaluate_text_model(df, spec, device)
    run_trajectory(NUMERIC_OUT)
    run_outcomes(os.path.join(NUMERIC_OUT, "visit_aging_scores.csv"), os.path.join(NUMERIC_OUT, "incident_disease_5y_minimal"))

    text_metrics = age_metrics(base.OUTPUT_DIR)
    numeric_metrics = age_metrics(NUMERIC_OUT)
    rows = [
        {"domain": "self-supervised next-visit loss", "metric": "best validation loss", "with_Qwen_embedding": float(min(x["valid_loss"] for x in json.load(open(os.path.join(base.OUTPUT_DIR, "training_history.json"))))), "numeric_only": numeric_valid},
        {"domain": "self-supervised next-visit loss", "metric": "test loss", "with_Qwen_embedding": text_test, "numeric_only": numeric_test},
        {"domain": "age calibration", "metric": "test baseline MAE (years)", "with_Qwen_embedding": text_metrics["test_baseline_age_calibration"]["mae"], "numeric_only": numeric_metrics["test_baseline_age_calibration"]["mae"]},
        {"domain": "age calibration", "metric": "test baseline correlation", "with_Qwen_embedding": text_metrics["test_baseline_age_calibration"]["correlation"], "numeric_only": numeric_metrics["test_baseline_age_calibration"]["correlation"]},
    ]
    pd.DataFrame(rows).to_csv(os.path.join(ABLA_OUT, "supplementary_table_embedding_ablation_overall.csv"), index=False, encoding="utf-8-sig")

    text_out = pd.read_csv(os.path.join(base.OUTPUT_DIR, "incident_disease_5y_minimal", "prediction_metrics.csv"))
    numeric_out = pd.read_csv(os.path.join(NUMERIC_OUT, "incident_disease_5y_minimal", "prediction_metrics.csv"))
    text_inc = pd.read_csv(os.path.join(base.OUTPUT_DIR, "incident_disease_5y_minimal", "incremental_value.csv"))
    numeric_inc = pd.read_csv(os.path.join(NUMERIC_OUT, "incident_disease_5y_minimal", "incremental_value.csv"))
    model_name = "clinical_plus_velocity"
    outcomes = ["hypertension", "diabetes", "fatty_liver", "dyslipidemia", "hyperuricemia", "anemia"]
    table = []
    for outcome in outcomes:
        t = text_out[(text_out.outcome == outcome) & (text_out.model == model_name)].iloc[0]
        n = numeric_out[(numeric_out.outcome == outcome) & (numeric_out.model == model_name)].iloc[0]
        ti = text_inc[(text_inc.outcome == outcome) & (text_inc.comparison == "velocity_vs_clinical")].iloc[0]
        ni = numeric_inc[(numeric_inc.outcome == outcome) & (numeric_inc.comparison == "velocity_vs_clinical")].iloc[0]
        table.append({"outcome": outcome, "with_embedding_test_auc": t.test_auc, "numeric_only_test_auc": n.test_auc,
                      "with_embedding_delta_auc": ti.delta_test_auc, "numeric_only_delta_auc": ni.delta_test_auc,
                      "with_embedding_delta_ci_low": ti.ci_low, "with_embedding_delta_ci_high": ti.ci_high,
                      "numeric_only_delta_ci_low": ni.ci_low, "numeric_only_delta_ci_high": ni.ci_high})
    pd.DataFrame(table).to_csv(os.path.join(ABLA_OUT, "supplementary_table_embedding_ablation_outcomes.csv"), index=False, encoding="utf-8-sig")
    print("ablation tables:", ABLA_OUT)


if __name__ == "__main__":
    main()
