#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轻量网页：数值指标 + 均值Embedding推理现有多系统GRU模型。"""
import json
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Streamlit 1.2 uses st.cache; newer versions use st.cache_resource.
if hasattr(st, "cache_resource"):
    cache_resource = st.cache_resource
else:
    cache_resource = lambda func: st.cache(allow_output_mutation=True)(func)

PALETTE = {
    "blush": "#FAEFEE",
    "sand": "#E6DAC3",
    "sage": "#DBE4C8",
    "green": "#6EB471",
    "teal": "#4FA688",
    "blue": "#377695",
    "ink": "#18324B",
    "muted": "#637487",
    "line": "#D9E2E7",
}

FEATURE_EN = {
    "AST/ALT": "AST/ALT ratio", "RBC分布宽度CV": "RDW-CV", "RBC分布宽度SD": "RDW-SD",
    "上皮细胞": "Urinary epithelial cells", "丙氨酸氨基转移酶": "ALT", "中性分叶核粒细胞百分率": "Neutrophils (%)",
    "中性分叶核粒细胞绝对值": "Neutrophils (absolute)", "乳酸脱氢酶": "LDH", "低密度脂蛋白": "LDL-C",
    "体重": "Body weight", "体重指数": "BMI", "单核细胞百分率": "Monocytes (%)", "单核细胞绝对值": "Monocytes (absolute)",
    "嗜碱性粒细胞百分率": "Basophils (%)", "嗜碱细胞绝对值": "Basophils (absolute)", "嗜酸性粒细胞百分率": "Eosinophils (%)",
    "嗜酸细胞绝对值": "Eosinophils (absolute)", "尿素": "Urea", "尿酸": "Uric acid", "平均红细胞HGB含量": "MCH",
    "平均红细胞HGB浓度": "MCHC", "平均红细胞体积": "MCV", "心率": "Heart rate", "总胆红素": "Total bilirubin",
    "总蛋白": "Total protein", "收缩压": "Systolic blood pressure", "比重": "Urine specific gravity", "淋巴细胞百分率": "Lymphocytes (%)",
    "淋巴细胞绝对值": "Lymphocytes (absolute)", "游离三碘甲状腺原氨酸": "Free T3", "游离甲状腺素": "Free T4", "球蛋白": "Globulin",
    "甲胎蛋白": "AFP", "电导率": "Urine conductivity", "病理管型": "Pathological casts", "癌胚抗原": "CEA", "白球比例": "Albumin/globulin ratio",
    "白细胞": "White blood cells", "白细胞计数": "WBC count", "白蛋白": "Albumin", "直接胆红素": "Direct bilirubin", "碱性磷酸酶": "ALP",
    "管型": "Urinary casts", "红细胞": "Urinary red blood cells", "红细胞压积": "Haematocrit", "红细胞计数": "RBC count", "细菌": "Urinary bacteria",
    "羟丁酸脱氢酶": "HBDH", "肌酐": "Creatinine", "肌酸激酶": "Creatine kinase", "胆固醇": "Total cholesterol", "胱抑素C": "Cystatin C",
    "腰围": "Waist circumference", "腰臀比": "Waist-to-hip ratio", "臀围": "Hip circumference", "舒张压": "Diastolic blood pressure", "葡萄糖": "Glucose",
    "血压结论": "Blood pressure interpretation", "血小板计数": "Platelet count", "血红蛋白": "Haemoglobin", "谷氨酰转肽酶": "GGT", "身高": "Height",
    "酸碱度": "Urine pH", "门冬氨酸氨转移酶": "AST", "间接胆红素": "Indirect bilirubin", "高密度脂蛋白": "HDL-C",
}


def inject_style():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Libre+Baskerville:wght@400;700&display=swap');
    :root {{ --ink:{PALETTE['ink']}; --blue:{PALETTE['blue']}; --teal:{PALETTE['teal']}; --green:{PALETTE['green']}; --line:{PALETTE['line']}; }}
    .stApp {{ background: linear-gradient(180deg, #ffffff 0%, {PALETTE['blush']} 100%); color: var(--ink); }}
    .block-container {{ max-width: 1240px; padding-top: 2rem; padding-bottom: 4rem; }}
    h1, h2, h3, p, label, [data-testid='stMetricLabel'], [data-testid='stMetricValue'] {{ font-family: 'DM Sans', Arial, sans-serif; color: var(--ink); }}
    h1 {{ font-family: 'Libre Baskerville', Georgia, serif !important; letter-spacing: -0.03em; }}
    .brand {{ display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); padding:0.25rem 0 0.9rem; margin-bottom:1.2rem; }}
    .brand-mark {{ color:var(--blue); font-size:1.15rem; font-weight:700; letter-spacing:.08em; }}
    .brand-tag {{ color:var(--teal); font-size:.72rem; font-weight:600; letter-spacing:.14em; text-transform:uppercase; }}
    .hero {{ background:rgba(255,255,255,.8); border:1px solid var(--line); border-radius:22px; padding:1.25rem 1.35rem 1rem; box-shadow:0 12px 35px rgba(55,118,149,.08); }}
    .hero-kicker {{ color:var(--teal); font-weight:700; text-transform:uppercase; letter-spacing:.14em; font-size:.7rem; }}
    .hero-title {{ color:var(--ink); font-family:'Libre Baskerville', Georgia, serif; font-size:2.25rem; line-height:1.12; margin:.3rem 0 .55rem; }}
    .hero-copy {{ color:{PALETTE['muted']}; max-width:690px; font-size:.95rem; line-height:1.55; }}
    .timeline {{ height:126px; margin-top:1rem; position:relative; overflow:hidden; border-radius:15px; background:linear-gradient(90deg,{PALETTE['blush']},{PALETTE['sage']},{PALETTE['sand']}); }}
    .timeline-line {{ position:absolute; left:6%; right:6%; top:63px; height:3px; background:var(--blue); opacity:.9; }}
    .timeline-dot {{ position:absolute; top:52px; width:24px; height:24px; border-radius:50%; border:4px solid white; box-shadow:0 0 0 2px var(--blue); background:var(--teal); }}
    .timeline-dot:nth-of-type(1) {{ left:8%; }} .timeline-dot:nth-of-type(2) {{ left:29%; background:var(--green); }} .timeline-dot:nth-of-type(3) {{ left:50%; background:var(--blue); }} .timeline-dot:nth-of-type(4) {{ left:71%; background:var(--teal); }} .timeline-dot:nth-of-type(5) {{ left:91%; background:var(--ink); }}
    .timeline-label {{ position:absolute; top:84px; transform:translateX(-50%); color:var(--ink); font-size:.68rem; font-weight:600; }}
    .timeline-label.l1 {{left:8%}} .timeline-label.l2 {{left:29%}} .timeline-label.l3 {{left:50%}} .timeline-label.l4 {{left:71%}} .timeline-label.l5 {{left:91%}}
    .section-label {{ color:var(--teal); font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin:1.6rem 0 .4rem; }}
    .info-card {{ background:white; border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem; min-height:100px; }}
    .info-card .num {{ color:var(--blue); font-size:1.4rem; font-weight:700; }}
    .info-card .label {{ color:var(--muted); font-size:.78rem; line-height:1.35; }}
    [data-testid='stFileUploader'] {{ background:rgba(255,255,255,.72); border:1px dashed var(--teal); border-radius:14px; padding:.5rem; }}
    .small-note {{ color:{PALETTE['muted']}; font-size:.78rem; line-height:1.45; }}
    footer {{ visibility:hidden; }}
    </style>
    """, unsafe_allow_html=True)


def hero():
    st.markdown(f"""
    <div class="brand"><div class="brand-mark">LONGITUDINAL AGEING LAB</div><div class="brand-tag">Research prototype · Multi-system health state</div></div>
    <div class="hero">
      <div class="hero-kicker">Aging trajectory intelligence</div>
      <div class="hero-title">From repeated check-ups<br>to a personal ageing trajectory</div>
      <div class="hero-copy">A compact research interface for estimating model age, age-gap dynamics and system-level health states from repeated health examinations.</div>
      <div class="timeline"><div class="timeline-line"></div><span class="timeline-dot"></span><span class="timeline-dot"></span><span class="timeline-dot"></span><span class="timeline-dot"></span><span class="timeline-dot"></span><span class="timeline-label l1">Visit 1</span><span class="timeline-label l2">Visit 2</span><span class="timeline-label l3">Visit 3</span><span class="timeline-label l4">Visit 4</span><span class="timeline-label l5">Visit 5+</span></div>
    </div>
    """, unsafe_allow_html=True)


def plot_trajectory(followup, model_age, gap, ages):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8})
    fig, ax = plt.subplots(2, 1, figsize=(9.2, 4.8), sharex=True, gridspec_kw={"height_ratios": [1.25, 1], "hspace": .08})
    fig.patch.set_facecolor("white")
    for a in ax: a.set_facecolor("white"); a.grid(axis="y", color=PALETTE["line"], linewidth=.6, alpha=.75); a.set_axisbelow(True)
    ax[0].plot(followup, ages, "o--", color=PALETTE["muted"], lw=1.2, ms=4, label="Chronological age")
    ax[0].plot(followup, model_age, "o-", color=PALETTE["blue"], lw=2.2, ms=4.5, label="Model age")
    ax[0].set_ylabel("Age (years)"); ax[0].legend(frameon=False, ncol=2, loc="upper left")
    ax[1].axhline(0, color=PALETTE["muted"], lw=.8)
    ax[1].plot(followup, gap, "o-", color=PALETTE["teal"], lw=2.0, ms=4.5)
    ax[1].fill_between(followup, 0, gap, color=PALETTE["sage"], alpha=.55)
    ax[1].set_xlabel("Follow-up time (years)"); ax[1].set_ylabel("Age gap (years)")
    ax[1].xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
    fig.tight_layout()
    return fig


def plot_systems(system_rows):
    df = pd.DataFrame(system_rows).sort_values("当前系统年龄差")
    labels = [x.replace("_", " ").title() for x in df["系统"]]
    colors = [PALETTE["blue"] if x >= 0 else PALETTE["green"] for x in df["当前系统年龄差"]]
    fig, ax = plt.subplots(figsize=(8.8, 3.4))
    ax.barh(labels, df["当前系统年龄差"], color=colors, alpha=.92, height=.58)
    ax.axvline(0, color=PALETTE["muted"], lw=.8)
    ax.set_xlabel("Current system age gap (years)")
    ax.grid(axis="x", color=PALETTE["line"], lw=.6); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    fig.tight_layout()
    return fig

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
MODEL_DIR = os.environ.get("HEALTH_STATE_MODEL_DIR", os.path.join(ROOT, "models", "multimodal"))
ART = os.path.join(MODEL_DIR, "web_artifacts")
sys.path.insert(0, BASE)
from health_state_gru import MultiSystemGRU

MODEL_PATH = os.path.join(MODEL_DIR, "multisystem_health_state_gru.pt")
SPEC_PATH = os.path.join(MODEL_DIR, "model_spec.json")
CAL_PATH = os.path.join(MODEL_DIR, "aging_calibration.json")


@cache_resource
def load_model():
    with open(SPEC_PATH, encoding="utf-8") as f:
        spec = json.load(f)
    with open(os.path.join(ART, "numeric_preprocess.json"), encoding="utf-8") as f:
        prep = json.load(f)
    with open(CAL_PATH, encoding="utf-8") as f:
        calibration = json.load(f)
    with open(os.path.join(ART, "system_calibration.json"), encoding="utf-8") as f:
        system_calibration = json.load(f)
    embedding_path = os.path.join(ART, "mean_report_embedding.npy")
    mean_embedding = np.load(embedding_path) if os.path.exists(embedding_path) else np.zeros(2560, dtype="float32")
    model = MultiSystemGRU(len(spec["numeric_features"]) * 2 + 3, spec["numeric_features"])
    # `weights_only` is unavailable in older server-side PyTorch versions.
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model, spec, prep, calibration, system_calibration, mean_embedding


def make_input(rows, features, prep):
    rows = rows.copy()
    rows["visit_date"] = pd.to_datetime(rows["visit_date"], errors="coerce")
    rows = rows.sort_values("visit_date").reset_index(drop=True)
    values = rows[features].apply(pd.to_numeric, errors="coerce").to_numpy("float32")
    observed = np.isfinite(values).astype("float32")
    values = np.where(np.isfinite(values), values, np.asarray(prep["mean"], dtype="float32"))
    values = np.clip((values - prep["mean"]) / prep["std"], -10, 10).astype("float32")
    sex = rows["sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"]).astype("float32").to_numpy()
    dates = rows["visit_date"]
    followup = ((dates - dates.iloc[0]).dt.days / 365.25).fillna(0).to_numpy("float32")
    mask = np.ones((len(rows), 1), dtype="float32")
    delta = np.zeros((len(rows), 1), dtype="float32")
    if len(rows) > 1:
        delta[1:, 0] = np.clip(np.maximum(np.diff(followup), 0) / 5, 0, 4)
    auxiliary = np.c_[sex[:, None], delta, mask]
    x = np.concatenate([values, observed, auxiliary], axis=1)[None, ...]
    return torch.from_numpy(x), followup, rows


def age_outputs(states, ages, sex, calibration):
    cal = calibration["calibration"]
    h = states[0].astype("float64")
    age = np.asarray(ages, dtype="float64")
    sex = np.asarray(sex, dtype="float64")
    z = (h - np.asarray(cal["mean"])) / np.asarray(cal["std"])
    beta = np.asarray(cal["beta"])
    model_age = np.c_[z, sex, np.ones(len(h))] @ beta
    gap = model_age - age
    return model_age, gap


def slope(time, value):
    if len(time) < 5 or np.ptp(time) < 5:
        return None
    t = time - np.mean(time)
    return float(np.sum(t * (value - np.mean(value))) / np.sum(t * t))


def main():
    st.set_page_config(page_title="Longitudinal Ageing Lab", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")
    inject_style()
    hero()
    st.markdown('<div class="section-label">Study interface</div>', unsafe_allow_html=True)
    st.markdown('<div class="small-note">This research prototype uses numerical examination features. A locally generated reference text embedding can be added for private deployment. It is not a clinical diagnostic tool.</div>', unsafe_allow_html=True)
    try:
        model, spec, prep, calibration, system_calibration, mean_embedding = load_model()
    except Exception as e:
        st.error("Model artifacts are not ready")
        st.code(str(e))
        st.info("Generate web_artifacts first by running: python build_web_artifacts.py")
        return

    features = spec["numeric_features"]
    defaults = dict(zip(features, prep["mean"]))
    example_rows = []
    for i in range(5):
        row = {feature: defaults[feature] for feature in features}
        row.update({"visit_date": f"{2020 + i}-01-01", "age": 40 + i, "sex": "男"})
        example_rows.append(row)
    example_csv = pd.DataFrame(example_rows)[["visit_date", "age", "sex"] + features].to_csv(index=False, encoding="utf-8-sig")
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="info-card"><div class="num">66</div><div class="label">Numerical health features</div></div>', unsafe_allow_html=True)
    c2.markdown('<div class="info-card"><div class="num">8</div><div class="label">Physiological systems</div></div>', unsafe_allow_html=True)
    c3.markdown('<div class="info-card"><div class="num">5+</div><div class="label">Visits recommended for velocity</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Input longitudinal records</div>', unsafe_allow_html=True)
    st.download_button("Download example CSV / template", example_csv, "example_longitudinal_visits.csv", "text/csv", help="Five visits across five years. Use it to test the complete trajectory workflow.")
    uploaded = st.file_uploader("Upload a longitudinal CSV", type=["csv"], help="Required columns: visit_date, age, sex, plus the 66 model features.")
    if uploaded is not None:
        rows = pd.read_csv(uploaded)
        missing = [x for x in ["visit_date", "age", "sex"] + features if x not in rows.columns]
        if missing:
            st.error("Missing required columns: " + ", ".join(missing[:20]))
            return
        st.success(f"Loaded {len(rows)} examination visits")
    else:
        st.markdown('<div class="section-label">Single-visit mode</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        date = c1.date_input("Examination date")
        age = c2.number_input("Chronological age", min_value=18.0, max_value=120.0, value=40.0, step=1.0)
        sex = c3.selectbox("Sex", ["男", "女"], format_func=lambda x: "Male" if x == "男" else "Female")
        use_defaults = st.checkbox("Use training-cohort reference means for empty values (demo mode)", value=True)
        values = {}
        for start in range(0, len(features), 11):
            subset = features[start:start + 11]
            with st.expander(f"Biomarkers {start + 1}–{start + len(subset)}", expanded=start == 0):
                cols = st.columns(3)
                for i, feature in enumerate(subset):
                    values[feature] = cols[i % 3].number_input(FEATURE_EN.get(feature, feature), value=float(defaults[feature]) if use_defaults else 0.0, format="%.4f", key=f"feature_{feature}", help=f"Model column: {feature}")
        rows = pd.DataFrame([{**values, "visit_date": str(date), "age": age, "sex": sex}])

    if not st.button("Estimate ageing trajectory"):
        return
    x, followup, rows = make_input(rows, features, prep)
    text = torch.from_numpy(np.repeat(mean_embedding[None, :], len(rows), axis=0)).float().unsqueeze(0)
    with torch.no_grad():
        states = model(x, text)[0].numpy()
    ages = pd.to_numeric(rows["age"], errors="coerce").fillna(0).to_numpy()
    sex_binary = rows["sex"].astype(str).str.upper().isin(["男", "M", "MALE", "1"]).astype(float).to_numpy()
    model_age, gap = age_outputs(states, ages, sex_binary, calibration)

    st.markdown('<div class="section-label">Trajectory readout</div>', unsafe_allow_html=True)
    last = -1
    c1, c2, c3 = st.columns(3)
    c1.metric("Current model age", f"{model_age[last]:.1f} y")
    c2.metric("Current age gap", f"{gap[last]:+.1f} y")
    c3.metric("Number of visits", str(len(rows)))
    if len(rows) >= 5 and np.ptp(followup) >= 5:
        velocity = slope(followup, gap)
        st.metric("Age-gap velocity", f"{velocity:+.3f} y/year")
        slow = calibration["metrics"]["slower_cutoff_from_train"]
        fast = calibration["metrics"]["accelerated_cutoff_from_train"]
        group = "Accelerated ageing" if velocity >= fast else "Slower ageing" if velocity <= slow else "Typical ageing"
        st.info(f"Current longitudinal pattern: **{group}** · cut-offs fixed from the training cohort")
    else:
        st.info("At least five visits spanning five years are required to estimate age-gap velocity under the study protocol. Current output reports model age and age gap only.")

    systems = spec["systems"]
    dim = int(spec["system_dimension"])
    system_rows = []
    for i, system in enumerate(systems):
        system_states = states[:, :, i * dim:(i + 1) * dim]
        cal = {"calibration": system_calibration[system]}
        s, g = age_outputs(system_states, ages, sex_binary, cal)
        system_rows.append({"System": system.replace("_", " ").title(), "Current system model age": round(float(s[last]), 2), "Current system age gap": round(float(g[last]), 2)})
    st.markdown('<div class="section-label">Multi-system health state</div>', unsafe_allow_html=True)
    st.pyplot(plot_systems([{"系统": x["System"].lower().replace(" ", "_"), "当前系统年龄差": x["Current system age gap"]} for x in system_rows]))
    st.dataframe(pd.DataFrame(system_rows))
    if len(rows) > 1:
        st.pyplot(plot_trajectory(followup, model_age, gap, ages))
    st.warning("Mean text embedding mode is active because the deployment server does not load Qwen. Validate sensitivity against full report embeddings before any clinical interpretation.")


if __name__ == "__main__":
    main()
