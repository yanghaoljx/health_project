#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从明细体检表构建：长期患者、每次体检一行的宽表。"""
import hashlib
import os
import re
from collections import defaultdict
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.environ.get("HEALTH_STATE_RAW_CSV", os.path.join(ROOT, "data", "raw_examinations.csv"))
OUT = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT, "Dataset"))
MAPPING = os.environ.get("HEALTH_STATE_ITEM_MAPPING", os.path.join(ROOT, "configs", "item_name_mapping.csv"))
CHUNK = 1_000_000
MIN_YEARS, MIN_VISITS, MAX_VISITS, COVERAGE = 10, 5, 20, .70
SALT = os.environ.get("PATIENT_KEY_SALT")

META = ["idcardno", "id_patient", "dateregister", "sex", "age"]
ITEM = ["examitem_name_r", "examitemvalues", "examitemvaluesnumber",
        "examitemvaluesnumber2", "examitemvaluesnumber3"]
NAME_MAP = {}

def key(x):
    if not SALT:
        raise RuntimeError("Set PATIENT_KEY_SALT before processing identifiable records")
    return hashlib.sha256((SALT + str(x)).encode()).hexdigest()[:16]

def item_name(x):
    if pd.isna(x): return ""
    x = str(x).strip().lstrip("*").strip()
    return NAME_MAP.get(x, x)

def read(cols):
    return pd.read_csv(INPUT, encoding="gb18030", usecols=cols,
                       chunksize=CHUNK, low_memory=False)

def dates(chunk):
    d = pd.to_datetime(chunk.dateregister, errors="coerce").dt.normalize()
    return d.where(d >= pd.Timestamp("2000-01-01"))

def find_patients():
    seen, meta = defaultdict(set), {}
    for c in read(["idcardno", "dateregister", "sex", "age"]):
        c["date"] = dates(c); c = c.dropna(subset=["idcardno", "date"])
        for p, g in c.groupby("idcardno", sort=False):
            seen[p].update(g.date.dt.strftime("%Y-%m-%d"))
            meta.setdefault(p, (g.sex.iloc[0], g.age.iloc[0]))
    out = {}
    for p, ds in seen.items():
        ds = sorted(ds); n = len(ds)
        years = (pd.Timestamp(ds[-1]) - pd.Timestamp(ds[0])).days / 365.25
        if MIN_VISITS <= n <= MAX_VISITS and years >= MIN_YEARS:
            out[p] = {"first_visit": ds[0], "last_visit": ds[-1],
                      "followup_years": round(years, 3), "n_visits": n,
                      "sex": meta[p][0], "baseline_age": meta[p][1]}
    return out

def common_items(patients):
    item_patients = defaultdict(set)
    cols = ["idcardno"] + ITEM
    for c in read(cols):
        c = c[c.idcardno.isin(patients)]
        c["item"] = c.examitem_name_r.map(item_name)
        has_value = c[ITEM[1:]].notna().any(axis=1)
        c = c[has_value & c.item.ne("")]
        for name, g in c.groupby("item", sort=False):
            item_patients[name].update(g.idcardno.unique())
    coverage = pd.DataFrame({"item": list(item_patients),
                             "patient_n": [len(x) for x in item_patients.values()]})
    coverage["patient_coverage"] = coverage.patient_n / len(patients)
    coverage = coverage.sort_values("patient_coverage", ascending=False)
    return set(coverage.loc[coverage.patient_coverage >= COVERAGE, "item"]), coverage

def build(patients, keep):
    visits, items = [], []
    cols = META + ITEM
    for c in read(cols):
        c = c[c.idcardno.isin(patients)].copy()
        if c.empty: continue
        c["date"] = dates(c); c = c.dropna(subset=["date"])
        c["item"] = c.examitem_name_r.map(item_name)
        visits.append(c[["idcardno", "id_patient", "date", "age", "sex"]])
        x = c[c.item.isin(keep)].copy()
        if x.empty: continue
        value = x[["examitemvaluesnumber", "examitemvaluesnumber2", "examitemvaluesnumber3"]].bfill(axis=1).iloc[:, 0]
        text = x.examitemvalues.astype("string").str.replace(",", "", regex=False)
        number = pd.to_numeric(text.str.extract(r"([-+]?\d+(?:\.\d+)?)", expand=False), errors="coerce")
        x["value"] = value.where(value.notna(), number).astype(object)
        raw = x.examitemvalues.astype("string").str.strip()
        x.loc[x.value.isna(), "value"] = raw[x.value.isna()]
        items.append(x[["idcardno", "date", "item", "value"]])
    v = pd.concat(visits).drop_duplicates(["idcardno", "date"])
    i = pd.concat(items).drop_duplicates(["idcardno", "date", "item"])
    w = v.merge(i.pivot_table(index=["idcardno", "date"], columns="item", values="value", aggfunc="first").reset_index(), on=["idcardno", "date"], how="left")
    w["patient_key"] = w.idcardno.map(key)
    w = w.drop(columns="idcardno").sort_values(["patient_key", "date"])
    w["visit_number"] = w.groupby("patient_key").cumcount() + 1
    w["followup_year"] = (w.date - w.groupby("patient_key").date.transform("min")).dt.days / 365.25
    return w.rename(columns={"date": "visit_date"})

def main():
    global NAME_MAP
    if os.path.exists(MAPPING):
        m = pd.read_csv(MAPPING, encoding="utf-8-sig")
        NAME_MAP = dict(zip(m.raw_item_name.astype(str), m.unified_item_name.astype(str)))
    patients = find_patients(); print("长期患者:", len(patients))
    keep, coverage = common_items(patients)
    os.makedirs(OUT, exist_ok=True)
    coverage.to_csv(os.path.join(OUT, "item_patient_coverage.csv"), index=False, encoding="utf-8-sig")
    summary = pd.DataFrame([{ "patient_key": key(p), **v} for p, v in patients.items()])
    summary.to_csv(os.path.join(OUT, "eligible_patient_summary.csv"), index=False, encoding="utf-8-sig")
    wide = build(patients, keep)
    wide.to_csv(os.path.join(OUT, "patient_visit_wide.csv"), index=False, encoding="utf-8-sig")
    print("完成:", len(wide), "次体检,", len(keep), "个项目")

if __name__ == "__main__": main()
