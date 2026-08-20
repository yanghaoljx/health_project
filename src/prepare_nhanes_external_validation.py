#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载并整理 NHANES 2017–2018，作为结构化分支的外部验证队列。

直接运行：python prepare_nhanes_external_validation.py
不使用 argparse；原始文件保存在 Dataset/NHANES_2017_2018/raw/。
"""

import json
import os
import urllib.request

import numpy as np
import pandas as pd


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT, "Dataset"))
OUT_DIR = os.path.join(DATA_DIR, "NHANES_2017_2018")
RAW_DIR = os.path.join(OUT_DIR, "raw")

FILES = {
    "DEMO_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
    "BMX_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.XPT",
    "BPX_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BPX_J.XPT",
    "BIOPRO_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BIOPRO_J.XPT",
    "GHB_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/GHB_J.XPT",
    "TRIGLY_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TRIGLY_J.XPT",
    "HDL_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/HDL_J.XPT",
    "TCHOL_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TCHOL_J.XPT",
    "CBC_J": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/CBC_J.XPT",
}


def download():
    os.makedirs(RAW_DIR, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(RAW_DIR, name + ".XPT")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print("已存在:", os.path.basename(path))
            continue
        print("下载:", name)
        urllib.request.urlretrieve(url, path)


def read(name):
    return pd.read_sas(os.path.join(RAW_DIR, name + ".XPT"), format="xport")


def col(df, *names):
    for name in names:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype="float32")


def main():
    download()
    tables = {name: read(name) for name in FILES}
    data = tables["DEMO_J"]
    for name in FILES:
        if name != "DEMO_J":
            data = data.merge(tables[name], on="SEQN", how="left", suffixes=("", "_" + name.lower()))

    out = pd.DataFrame({
        "SEQN": data["SEQN"].astype(int),
        "age": col(data, "RIDAGEYR"),
        "sex": data["RIAGENDR"].map({1: "M", 2: "F"}).fillna("unknown"),
        "race_ethnicity": data.get("RIDRETH3", pd.Series(np.nan, index=data.index)),
        "survey_weight_mec": col(data, "WTMEC2YR"),
        "survey_stratum": col(data, "SDMVSTRA"),
        "survey_psu": col(data, "SDMVPSU"),
        "height": col(data, "BMXHT"),
        "weight": col(data, "BMXWT"),
        "waist": col(data, "BMXWAIST"),
        "hip": col(data, "BMXHIP"),
        "BMI": col(data, "BMXBMI"),
        "systolic_bp": col(data, "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"),
        "diastolic_bp": col(data, "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"),
        "heart_rate": col(data, "BPXCHR"),
        "glucose_mmol_l": col(data, "LBXSGLSI", "LBXSGL") * (1 if "LBXSGLSI" in data else 0.0555),
        "hba1c_pct": col(data, "LBXGH"),
        "total_cholesterol_mmol_l": col(data, "LBDSCHSI", "LBXTC") * (1 if "LBDSCHSI" in data else 0.02586),
        "hdl_mmol_l": col(data, "LBDHDDSI", "LBDHDD") * (1 if "LBDHDDSI" in data else 0.02586),
        "triglycerides_mmol_l": col(data, "LBDSTRSI", "LBXTR") * (1 if "LBDSTRSI" in data else 0.01129),
        "ldl_mmol_l": col(data, "LBDLDLSI", "LBDLDL") * (1 if "LBDLDLSI" in data else 0.02586),
        "ALT": col(data, "LBXSATSI", "LBXSAT"),
        "AST": col(data, "LBXSASSI", "LBXSAS"),
        "ALP": col(data, "LBXSAPSI", "LBXSAP"),
        "albumin_g_l": col(data, "LBDSALSI", "LBXALB") * (1 if "LBDSALSI" in data else 10),
        "total_protein_g_l": col(data, "LBDSTPSI", "LBXTP") * (1 if "LBDSTPSI" in data else 10),
        "total_bilirubin_umol_l": col(data, "LBDSTBSI", "LBXSTB") * (1 if "LBDSTBSI" in data else 17.1),
        "creatinine_umol_l": col(data, "LBDSCRSI", "LBXSCR") * (1 if "LBDSCRSI" in data else 88.4),
        "BUN_mmol_l": col(data, "LBDSBUSI", "LBXSBU") * (1 if "LBDSBUSI" in data else 0.357),
        "uric_acid_umol_l": col(data, "LBDSUASI", "LBXSUA") * (1 if "LBDSUASI" in data else 59.48),
        "GGT": col(data, "LBXSGTSI", "LBXSGTS"),
        "hemoglobin_g_l": col(data, "LBXHGB") * 10,
        "WBC": col(data, "LBXWBCSI", "LBXWBC"),
        "platelets": col(data, "LBXPLTSI", "LBXPLT"),
        "MCV": col(data, "LBXMCVSI", "LBXMCV"),
        "RDW": col(data, "LBXRDW"),
        "RBC": col(data, "LBXRBCSI"),
        "haematocrit": col(data, "LBXHCT"),
        "MCH": col(data, "LBXMCHSI", "LBXMCH"),
        "MCHC": col(data, "LBXMCHCSI", "LBXMCHC"),
        "lymphocyte_pct": col(data, "LBXLYPCT"),
        "monocyte_pct": col(data, "LBXMOPCT"),
        "neutrophil_pct": col(data, "LBXNEPCT"),
        "eosinophil_pct": col(data, "LBXEOPCT"),
        "basophil_pct": col(data, "LBXBAPCT"),
        "lymphocyte_abs": col(data, "LBDLYMNO"),
        "monocyte_abs": col(data, "LBDMONO"),
        "neutrophil_abs": col(data, "LBDNENO"),
        "eosinophil_abs": col(data, "LBDEONO"),
        "basophil_abs": col(data, "LBDBANO"),
        "LDH": col(data, "LBXSLDSI", "LBXSLD"),
        "CK": col(data, "LBXSCK"),
    })
    out["globulin_g_l"] = out["total_protein_g_l"] - out["albumin_g_l"]
    out["albumin_globulin_ratio"] = out["albumin_g_l"] / out["globulin_g_l"].replace(0, np.nan)
    out["waist_hip_ratio"] = out["waist"] / out["hip"].replace(0, np.nan)
    out = out[out["age"] >= 18].drop_duplicates("SEQN").reset_index(drop=True)
    out.to_csv(os.path.join(OUT_DIR, "nhanes_2017_2018_harmonized.csv"), index=False, encoding="utf-8-sig")

    mapping = pd.DataFrame([
        ["age", "RIDAGEYR", "years", "direct"], ["sex", "RIAGENDR", "M/F", "1=M, 2=F"],
        ["height", "BMXHT", "cm", "direct"], ["weight", "BMXWT", "kg", "direct"],
        ["waist", "BMXWAIST", "cm", "direct"], ["BMI", "BMXBMI", "kg/m2", "direct"],
        ["systolic_bp", "BPXSY1–BPXSY4", "mmHg", "first available"],
        ["diastolic_bp", "BPXDI1–BPXDI4", "mmHg", "first available"],
        ["glucose_mmol_l", "LBXSGLSI or LBXSGL", "mmol/L", "mg/dL × 0.0555 when needed"],
        ["hba1c_pct", "LBXGH", "%", "direct"],
        ["total_cholesterol_mmol_l", "LBDSCHSI or LBXTC", "mmol/L", "mg/dL × 0.02586 when needed"],
        ["hdl_mmol_l", "LBDHDDSI or LBDHDD", "mmol/L", "mg/dL × 0.02586 when needed"],
        ["triglycerides_mmol_l", "LBDSTRSI or LBXTR", "mmol/L", "mg/dL × 0.01129 when needed"],
        ["ldl_mmol_l", "LBDLDLSI or LBDLDL", "mmol/L", "mg/dL × 0.02586 when needed"],
        ["creatinine_umol_l", "LBDSCRSI or LBXSCR", "µmol/L", "mg/dL × 88.4 when needed"],
        ["albumin_g_l", "LBDSALSI or LBXALB", "g/L", "g/dL × 10 when needed"],
        ["hemoglobin_g_l", "LBXHGB", "g/L", "g/dL × 10"],
    ], columns=["harmonized_feature", "NHANES_variable", "unit", "processing"])
    mapping.to_csv(os.path.join(OUT_DIR, "nhanes_variable_mapping.csv"), index=False, encoding="utf-8-sig")

    summary = {
        "cycle": "2017-2018",
        "adult_n": int(len(out)),
        "source": "CDC/NCHS NHANES public XPT files",
        "text_embedding_available": False,
        "design_variables": ["survey_weight_mec", "survey_stratum", "survey_psu"],
        "note": "Cross-sectional external validation of structured numeric model age; not longitudinal velocity validation.",
        "feature_nonmissing_pct": out.notna().mean().round(6).to_dict(),
    }
    with open(os.path.join(OUT_DIR, "nhanes_data_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("NHANES adults:", len(out))
    print("output:", OUT_DIR)


if __name__ == "__main__":
    main()
