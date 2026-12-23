"""Estimate model ages, OLS slopes and training-referenced ageing-pace groups."""
import argparse

import numpy as np
import pandas as pd
import torch

from .model import ReferenceClock, SYSTEMS
from .prepare import private_directory, read_split, transform

OUTPUTS = ("global", *SYSTEMS)
AGE_BINS = [18, 30, 40, 50, 60, 70, 111]


@torch.inference_mode()
def predict_visits(model, prep, visits, embedding):
    if visits.duplicated(["patient_key", "visit_date"]).any():
        raise ValueError("Resolve duplicate participant dates before estimating pace.")
    model.eval()
    parts = []
    for i in range(0, len(visits), 4096):
        block = visits.iloc[i:i + 4096]
        inputs = transform(block, embedding, prep)
        for start in range(0, len(block), 512):
            tensors = (torch.from_numpy(x[start:start + 512]) for x in inputs)
            p, s, _ = model(*tensors)
            parts.append(np.column_stack([p.numpy(), s.numpy()]))
    ages = np.concatenate(parts) * prep["age_std"] + prep["age_mean"]
    if not np.isfinite(ages).all():
        raise FloatingPointError("Nonfinite age estimate.")
    out = visits[["patient_key", "visit_date", "age"]].copy()
    for j, key in enumerate(OUTPUTS):
        out[f"model_age_{key}"] = ages[:, j].astype(np.float64)
    out = out.sort_values(["patient_key", "visit_date"]).reset_index(drop=True)
    base = out.groupby("patient_key")
    out["baseline_age"] = base.age.transform("first")
    elapsed = out.visit_date - base.visit_date.transform("first")
    out["time_years"] = elapsed.dt.total_seconds() / (365.25 * 86400)
    for key in OUTPUTS:
        col = f"model_age_{key}"
        out[f"anchored_age_{key}"] = out.baseline_age + out[col] - base[col].transform("first")
    return out


def slopes(visits):
    """Estimate eight OLS slopes with a free intercept when follow-up suffices."""
    rows = []
    columns = [f"model_age_{s}" for s in OUTPUTS]
    for key, group in visits.groupby("patient_key", sort=False):
        x = group.time_years.to_numpy(dtype=np.float64)
        span = float(np.ptp(x))
        beta = np.full(len(OUTPUTS), np.nan)
        if len(x) >= 3 and span >= 2:
            y = group[columns].to_numpy(dtype=np.float64)
            xc = x - x.mean()
            beta = (xc[:, None] * (y - y.mean(axis=0))).sum(axis=0) / (xc @ xc)
        for system, value in zip(OUTPUTS, beta):
            rows.append((key, system, group.baseline_age.iloc[0], len(x), span, value))
    out = pd.DataFrame(rows, columns=["patient_key", "system", "baseline_age",
                                      "n_visits", "followup_years", "beta"])
    out["baseline_age_band"] = pd.cut(out.baseline_age, AGE_BINS, right=False)
    return out


STRATA = ["system", "baseline_age_band"]


def thresholds(train):
    valid = train.dropna(subset=["beta"])
    if valid.empty:
        raise ValueError("No eligible training trajectories.")
    ref = valid.groupby(STRATA, observed=True).beta.quantile([0.25, 0.75]).unstack()
    return ref.rename(columns={0.25: "P25_age_stratified", 0.75: "P75_age_stratified"})


def classify(pace, reference):
    out = pace.join(reference, on=STRATA)
    out["pace_group_age_stratified"] = np.select(
        [out.beta.isna(), out.P25_age_stratified.isna(),
         out.beta < out.P25_age_stratified, out.beta > out.P75_age_stratified],
        ["Insufficient follow-up", "No training reference", "Decelerated", "Accelerated"],
        default="Typical",
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    splits = ("train", "validation", "external")
    for key in splits:
        parser.add_argument("--" + key, nargs=2, metavar=("CSV", "NPY"), required=key == "train")
    args = parser.parse_args()
    out = private_directory(args.out)
    torch.set_num_threads(4)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    prep = ck["preprocessing"]
    model = ReferenceClock("multisystem", prep)
    model.ablation = ck["ablation"]
    model.load_state_dict(ck["state_dict"], strict=True)
    seen = set()
    for split in splits:
        paths = getattr(args, split)
        if paths is None:
            continue
        records, text = read_split(paths, model.ablation == "no_text")
        keys = set(records.patient_key)
        if seen & keys:
            raise ValueError("Participant overlap across splits.")
        seen.update(keys)
        visits = predict_visits(model, prep, records, text)
        pace = slopes(visits)
        if split == "train":
            reference = thresholds(pace)
            reference.to_csv(out / "reference_thresholds_by_age.csv")
        visits.to_csv(out / f"{split}_visits.csv", index=False)
        classify(pace, reference).to_csv(out / f"{split}_pace.csv", index=False)


if __name__ == "__main__":
    main()
