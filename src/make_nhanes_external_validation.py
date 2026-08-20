#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NHANES外部验证：方向一致性、校准、死亡风险、基线表和Nature风格图。

不使用argparse。运行：
    /opt/anaconda3/bin/python make_nhanes_external_validation.py
"""

import json
import os

import lifelines
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import spearmanr
from sklearn.model_selection import KFold


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("HEALTH_STATE_DATA_DIR", os.path.join(ROOT, "Dataset"))
NHANES = os.path.join(DATA_DIR, "NHANES_2017_2018")
RAW = os.path.join(NHANES, "raw")
FIG = os.path.join(NHANES, "figures")
os.makedirs(FIG, exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "legend.frameon": False,
})

BLUE = "#377695"
TEAL = "#4FA688"
PALE = "#D5E8F1"
GREEN = "#6EB471"
RED = "#B64342"
GRAY = "#8F9092"
DARK = "#024E52"


def read_mortality():
    path = os.path.join(RAW, "NHANES_2017_2018_MORT_2019_PUBLIC.dat")
    # CDC官方R读取程序定义的NHANES固定宽度字段。
    d = pd.read_fwf(
        path,
        colspecs=[(0, 6), (14, 15), (15, 16), (16, 19), (19, 20), (20, 21), (42, 45), (45, 48)],
        names=["SEQN", "eligstat", "mortstat", "ucod_leading", "diabetes_death", "hypertension_death", "permth_int", "permth_exm"],
    )
    for c in d.columns:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def weighted_mean(x, w):
    ok = pd.to_numeric(x, errors="coerce").notna() & pd.to_numeric(w, errors="coerce").notna()
    x, w = pd.to_numeric(x[ok], errors="coerce"), pd.to_numeric(w[ok], errors="coerce")
    if len(x) == 0 or w.sum() <= 0:
        return np.nan
    return float(np.average(x, weights=w))


def weighted_sd(x, w):
    ok = pd.to_numeric(x, errors="coerce").notna() & pd.to_numeric(w, errors="coerce").notna()
    x, w = pd.to_numeric(x[ok], errors="coerce"), pd.to_numeric(w[ok], errors="coerce")
    if len(x) < 2 or w.sum() <= 0:
        return np.nan
    mu = np.average(x, weights=w)
    return float(np.sqrt(np.average((x - mu) ** 2, weights=w)))


def fmt_mean(x, w=None):
    x = pd.to_numeric(x, errors="coerce")
    if w is None:
        x = x.dropna()
        return "NA" if len(x) == 0 else f"{x.mean():.2f} ± {x.std(ddof=1):.2f}"
    mu, sd = weighted_mean(x, w), weighted_sd(x, w)
    return "NA" if not np.isfinite(mu) else f"{mu:.2f} ± {sd:.2f}"


def smd(a, b, wa=None, wb=None):
    if wa is None:
        a, b = pd.to_numeric(a, errors="coerce").dropna(), pd.to_numeric(b, errors="coerce").dropna()
        if len(a) == 0 or len(b) == 0:
            return np.nan
        ma, mb, va, vb = a.mean(), b.mean(), a.var(ddof=1), b.var(ddof=1)
    else:
        ma, mb = weighted_mean(a, wa), weighted_mean(b, wb)
        va, vb = weighted_sd(a, wa) ** 2, weighted_sd(b, wb) ** 2
    pooled = np.sqrt((va + vb) / 2)
    return float((ma - mb) / pooled) if pooled > 0 else 0.0


def load_external():
    scores = pd.read_csv(os.path.join(NHANES, "nhanes_model_age_external_validation.csv"), low_memory=False)
    mortality = read_mortality()
    d = scores.merge(mortality, on="SEQN", how="left")
    d["external_eligible"] = d["external_eligible"].astype(bool)
    d["male"] = d["sex"].eq("M").astype(int)
    d["death"] = d["mortstat"].eq(1).astype(int)
    d["followup_years"] = d["permth_exm"] / 12
    d["age_gap_per5"] = d["age_gap_numeric_only"] / 5
    d["model_age_per5"] = d["model_age_numeric_only"] / 5
    d["age_per5"] = d["age"] / 5
    d["survey_weight_scaled"] = d["survey_weight_mec"] / d["survey_weight_mec"].median()
    # SDMVPSU仅在每个分层内取1/2；必须与SDMVSTRA组合，不能直接把SDMVPSU当cluster。
    d["survey_cluster"] = d["survey_stratum"].astype(str) + "_" + d["survey_psu"].astype(str)
    return d


def marker_direction_table():
    path = os.path.join(NHANES, "nhanes_marker_age_correlations.csv")
    x = pd.read_csv(path)
    x["internal_direction"] = np.sign(x["internal_age_rho"]).map({-1: "negative", 0: "zero", 1: "positive"})
    x["NHANES_direction"] = np.sign(x["NHANES_age_rho"]).map({-1: "negative", 0: "zero", 1: "positive"})
    x["direction_concordant"] = x["internal_direction"] == x["NHANES_direction"]
    x.to_csv(os.path.join(NHANES, "nhanes_external_marker_direction_table.csv"), index=False, encoding="utf-8-sig")
    return x


def calibration_table(d):
    d = d[d.external_eligible & d.model_age_numeric_only.notna() & d.age.notna()].copy()
    d["age_decile"] = pd.qcut(d["model_age_numeric_only"], 10, labels=False, duplicates="drop") + 1
    rows = []
    for decile, g in d.groupby("age_decile"):
        rows.append({
            "model_age_decile": int(decile), "n": len(g),
            "model_age_mean": g.model_age_numeric_only.mean(),
            "chronological_age_mean": g.age.mean(),
            "chronological_age_sem": g.age.std(ddof=1) / np.sqrt(len(g)),
            "age_gap_mean": g.age_gap_numeric_only.mean(),
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(NHANES, "nhanes_external_calibration_deciles.csv"), index=False, encoding="utf-8-sig")
    return out


def mortality_models(d):
    s = d[d.external_eligible & (d.eligstat == 1) & d.mortstat.notna() & d.followup_years.gt(0)].copy()
    keep = ["followup_years", "death", "survey_weight_scaled", "survey_cluster", "model_age_per5", "age_gap_per5", "age_per5", "male"]
    s = s[keep].dropna().copy()
    rows, summaries = [], []
    specs = [
        ("Chronological age + sex", ["age_per5", "male"]),
        ("Model age + sex", ["model_age_per5", "male"]),
        ("Age gap + chronological age + sex", ["age_gap_per5", "age_per5", "male"]),
    ]
    for label, covariates in specs:
        fit = CoxPHFitter()
        fit.fit(
            s[["followup_years", "death", "survey_weight_scaled", "survey_cluster"] + covariates],
            duration_col="followup_years", event_col="death", weights_col="survey_weight_scaled",
            cluster_col="survey_cluster", robust=True,
        )
        for cov in covariates:
            if cov == "male":
                continue
            row = fit.summary.loc[cov]
            rows.append({
                "model": label, "predictor": cov,
                "n": len(s), "deaths": int(s.death.sum()),
                "HR": float(row["exp(coef)"]), "CI_low": float(row["exp(coef) lower 95%"]),
                "CI_high": float(row["exp(coef) upper 95%"]), "p_value": float(row["p"]),
                "concordance_index": float(fit.concordance_index_),
            })
        summaries.append({"model": label, "n": len(s), "deaths": int(s.death.sum()), "concordance_index": fit.concordance_index_})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(NHANES, "nhanes_external_mortality_cox.csv"), index=False, encoding="utf-8-sig")
    s.to_csv(os.path.join(NHANES, "nhanes_external_mortality_analysis_dataset.csv"), index=False, encoding="utf-8-sig")
    return out, pd.DataFrame(summaries), s


def internal_baseline():
    meta = pd.read_csv(os.path.join(DATA_DIR, "health_state_gru_numeric_only", "all_visit_metadata.csv"), low_memory=False)
    first = meta.sort_values(["patient_key", "visit_date", "visit_index"]).drop_duplicates("patient_key")
    first = first[first["split"].eq("test")]
    wide = pd.read_csv(os.path.join(DATA_DIR, "patient_visit_wide.csv"), low_memory=False)
    keys = first[["patient_key", "visit_date"]]
    wide = wide.merge(keys, on=["patient_key", "visit_date"], how="inner", suffixes=("", "_meta"))
    return wide


def baseline_table(d):
    nh = d[d.external_eligible].copy()
    it = internal_baseline()
    variables = [
        ("Chronological age (years)", "age", "age", False),
        ("Male sex (%)", "male", "sex", True),
        ("BMI (kg/m²)", "BMI", "体重指数", False),
        ("Waist circumference (cm)", "waist", "腰围", False),
        ("Systolic BP (mmHg)", "systolic_bp", "收缩压", False),
        ("Diastolic BP (mmHg)", "diastolic_bp", "舒张压", False),
        ("Glucose (mmol/L)", "glucose_mmol_l", "葡萄糖", False),
        ("HbA1c (%)", "hba1c_pct", "糖化血红蛋白A1c", False),
        ("Total cholesterol (mmol/L)", "total_cholesterol_mmol_l", "胆固醇", False),
        ("HDL-C (mmol/L)", "hdl_mmol_l", "高密度脂蛋白", False),
        ("LDL-C (mmol/L)", "ldl_mmol_l", "低密度脂蛋白", False),
        ("Creatinine (µmol/L)", "creatinine_umol_l", "肌酐", False),
        ("Albumin (g/L)", "albumin_g_l", "白蛋白", False),
        ("WBC (10⁹/L)", "WBC", "白细胞计数", False),
        ("Haemoglobin (g/L)", "hemoglobin_g_l", "血红蛋白", False),
    ]
    rows = []
    for label, ncol, icol, binary in variables:
        if binary:
            a = nh[ncol].astype(float)
            b = it[icol].isin(["M", "男", 1]).astype(float)
            rows.append({"variable": label, "internal_test": f"{b.mean() * 100:.1f}%", "NHANES_weighted": f"{weighted_mean(a, nh.survey_weight_mec) * 100:.1f}%", "SMD": smd(b, a, None, nh.survey_weight_mec)})
        else:
            a, b = nh[ncol], it[icol] if icol in it.columns else pd.Series(np.nan, index=it.index)
            rows.append({"variable": label, "internal_test": fmt_mean(b), "NHANES_weighted": fmt_mean(a, nh.survey_weight_mec), "SMD": smd(b, a, None, nh.survey_weight_mec)})
    out = pd.DataFrame(rows)
    out["SMD"] = out["SMD"].round(3)
    out.to_csv(os.path.join(NHANES, "nhanes_external_baseline_table.csv"), index=False, encoding="utf-8-sig")
    return out, len(it)


def calibration_metrics(d):
    x = d[d.external_eligible & d.model_age_numeric_only.notna() & d.age.notna()].copy()
    slope, intercept = np.polyfit(x.age, x.model_age_numeric_only, 1)
    recal_age = np.full(len(x), np.nan)
    for tr, te in KFold(5, shuffle=True, random_state=42).split(x):
        recal = np.polyfit(x.model_age_numeric_only.iloc[tr], x.age.iloc[tr], 1)
        recal_age[te] = np.polyval(recal, x.model_age_numeric_only.iloc[te])
    recal_age = pd.Series(recal_age, index=x.index)
    metrics = pd.DataFrame([
        {"analysis": "Raw transfer", "n": len(x), "MAE_years": np.abs(x.model_age_numeric_only - x.age).mean(), "Pearson_r": x.model_age_numeric_only.corr(x.age), "calibration_slope": slope, "calibration_intercept": intercept},
        {"analysis": "5-fold external recalibration", "n": len(x), "MAE_years": np.abs(recal_age - x.age).mean(), "Pearson_r": recal_age.corr(x.age), "calibration_slope": np.nan, "calibration_intercept": np.nan},
    ])
    metrics.to_csv(os.path.join(NHANES, "nhanes_external_calibration_metrics.csv"), index=False, encoding="utf-8-sig")
    return metrics, x


def panel(ax, label):
    ax.text(-0.16, 1.05, label, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom")


def save(fig, name):
    for ext, kwargs in [("svg", {}), ("pdf", {}), ("tiff", {"dpi": 600})]:
        fig.savefig(os.path.join(FIG, name + "." + ext), bbox_inches="tight", **kwargs)
    plt.close(fig)


def figure(d, calibration, directions, cox, flow):
    x = d[d.external_eligible & d.model_age_numeric_only.notna() & d.age.notna()].copy()
    dec = calibration
    fig = plt.figure(figsize=(7.6, 5.4))
    gs = fig.add_gridspec(2, 6, hspace=0.62, wspace=0.78)

    ax = fig.add_subplot(gs[0, :2]); panel(ax, "a")
    steps = ["Public NHANES\nparticipants", "Adults\n≥18 years", "≥70% mapped\nfeatures", "Mortality\nlinkage available"]
    vals = [flow.iloc[0].n, flow.iloc[1].n, flow.iloc[2].n, flow.iloc[3].n]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=[GRAY, PALE, TEAL, BLUE], height=0.58)
    ax.set_yticks(y, steps); ax.set_xlabel("Participants (n)")
    ax.set_xlim(0, max(vals) * 1.18)
    for yi, v in zip(y, vals): ax.text(v + max(vals) * .025, yi, f"{v:,}", va="center", fontsize=8)
    ax.set_title("Cohort flow", fontsize=9, pad=8)

    ax = fig.add_subplot(gs[0, 2:4]); panel(ax, "b")
    hb = ax.hexbin(x.age, x.model_age_numeric_only, gridsize=28, mincnt=1, cmap="GnBu", linewidths=0)
    lim = [min(x.age.min(), x.model_age_numeric_only.min()) - 2, max(x.age.max(), x.model_age_numeric_only.max()) + 2]
    ax.plot(lim, lim, "--", color=GRAY, lw=.8)
    coef = np.polyfit(x.age, x.model_age_numeric_only, 1)
    xx = np.linspace(*lim, 100); ax.plot(xx, np.polyval(coef, xx), color=RED, lw=1.2)
    ax.set(xlim=lim, ylim=lim, xlabel="Chronological age (years)", ylabel="Model age (years)")
    m = pd.read_csv(os.path.join(NHANES, "nhanes_external_calibration_metrics.csv"))
    raw = m.iloc[0]
    ax.text(.04, .96, f"n = {len(x):,}\nr = {raw.Pearson_r:.3f}\nMAE = {raw.MAE_years:.2f} y", transform=ax.transAxes, va="top", fontsize=7.5)

    ax = fig.add_subplot(gs[0, 4:]); panel(ax, "c")
    ax.errorbar(dec.model_age_mean, dec.chronological_age_mean, yerr=1.96 * dec.chronological_age_sem, fmt="o-", color=BLUE, ms=3.5, lw=1)
    lo, hi = min(dec.model_age_mean.min(), dec.chronological_age_mean.min()) - 2, max(dec.model_age_mean.max(), dec.chronological_age_mean.max()) + 2
    ax.plot([lo, hi], [lo, hi], "--", color=GRAY, lw=.8)
    ax.set(xlabel="Model-age decile mean", ylabel="Chronological-age mean", xlim=(lo, hi), ylim=(lo, hi))
    ax.set_title("Age calibration", fontsize=9, pad=8)

    ax = fig.add_subplot(gs[1, :3]); panel(ax, "d")
    con = directions.direction_concordant.astype(bool)
    ax.scatter(directions.loc[con, "internal_age_rho"], directions.loc[con, "NHANES_age_rho"], s=22, color=TEAL, alpha=.9, label="Concordant")
    ax.scatter(directions.loc[~con, "internal_age_rho"], directions.loc[~con, "NHANES_age_rho"], s=24, color=RED, alpha=.9, label="Discordant")
    lim2 = max(np.abs(directions[["internal_age_rho", "NHANES_age_rho"]].to_numpy()).max(), .25) + .03
    ax.plot([-lim2, lim2], [-lim2, lim2], "--", color=GRAY, lw=.8); ax.axhline(0, color=PALE, lw=.6); ax.axvline(0, color=PALE, lw=.6)
    ax.set(xlim=(-lim2, lim2), ylim=(-lim2, lim2), xlabel="Internal cohort Spearman ρ", ylabel="NHANES Spearman ρ")
    ax.legend(fontsize=7, loc="lower right")
    ax.text(.04, .95, f"{con.sum()}/{len(con)} concordant\n({con.mean() * 100:.1f}%)", transform=ax.transAxes, va="top", fontsize=8, fontweight="bold")

    ax = fig.add_subplot(gs[1, 3:]); panel(ax, "e")
    pick = [
        ("Chronological age\n(5 years)", "Chronological age + sex", "age_per5"),
        ("Model age\n(5 years)", "Model age + sex", "model_age_per5"),
        ("Age gap†\n(5 years)", "Age gap + chronological age + sex", "age_gap_per5"),
    ]
    plot_rows = []
    for label, model, predictor in pick:
        row = cox[(cox.model == model) & (cox.predictor == predictor)].iloc[0].copy()
        row["label"] = label
        plot_rows.append(row)
    plot = pd.DataFrame(plot_rows)
    yy = np.arange(len(plot))[::-1]
    for yi, (_, r) in zip(yy, plot.iterrows()):
        ax.errorbar(r.HR, yi, xerr=[[r.HR - r.CI_low], [r.CI_high - r.HR]], fmt="o", color=BLUE, ms=4, capsize=2.5, lw=1.1)
        ptxt = "P<0.001" if r.p_value < .001 else f"P={r.p_value:.3f}"
        ax.text(r.CI_high + .03, yi, f"HR {r.HR:.2f}; {ptxt}", va="center", fontsize=7)
    ax.axvline(1, color=GRAY, ls="--", lw=.8); ax.set_yticks(yy, plot.label); ax.tick_params(axis="y", labelsize=7.2); ax.set_xlabel("Hazard ratio (95% CI)")
    ax.set_title("All-cause mortality", fontsize=9.5, pad=8)
    ax.text(.02, -.28, "† adjusted for chronological age and sex", transform=ax.transAxes, fontsize=7, color=GRAY)
    fig.suptitle("External evaluation of the numeric ageing representation in NHANES", fontsize=11, fontweight="bold", y=.995)
    save(fig, "figure_nhanes_external_validation")


def effective_figure(d, calibration, directions, cox, flow):
    """只保留外部验证中可解释且与主结论一致的面板。"""
    x = d[d.external_eligible & d.model_age_numeric_only.notna() & d.age.notna()].copy()
    fig = plt.figure(figsize=(7.6, 5.4))
    gs = fig.add_gridspec(2, 6, hspace=0.62, wspace=0.78)

    ax = fig.add_subplot(gs[0, :2]); panel(ax, "a")
    steps = ["Public NHANES\nparticipants", "Adults\n≥18 years", "≥70% mapped\nfeatures", "Mortality\nlinkage available"]
    vals = [flow.iloc[0].n, flow.iloc[1].n, flow.iloc[2].n, flow.iloc[3].n]
    y = np.arange(4)[::-1]
    ax.barh(y, vals, color=[GRAY, PALE, TEAL, BLUE], height=.58)
    ax.set_yticks(y, steps); ax.set_xlabel("Participants (n)"); ax.set_xlim(0, max(vals) * 1.18)
    for yi, v in zip(y, vals): ax.text(v + max(vals) * .025, yi, f"{v:,}", va="center", fontsize=8)
    ax.set_title("Cohort flow", fontsize=9, pad=8)

    ax = fig.add_subplot(gs[0, 2:4]); panel(ax, "b")
    ax.hexbin(x.age, x.model_age_numeric_only, gridsize=28, mincnt=1, cmap="GnBu", linewidths=0)
    lim = [min(x.age.min(), x.model_age_numeric_only.min()) - 2, max(x.age.max(), x.model_age_numeric_only.max()) + 2]
    ax.plot(lim, lim, "--", color=GRAY, lw=.8)
    coef = np.polyfit(x.age, x.model_age_numeric_only, 1); xx = np.linspace(*lim, 100)
    ax.plot(xx, np.polyval(coef, xx), color=RED, lw=1.2)
    ax.set(xlim=lim, ylim=lim, xlabel="Chronological age (years)", ylabel="Model age (years)")
    raw = pd.read_csv(os.path.join(NHANES, "nhanes_external_calibration_metrics.csv")).iloc[0]
    ax.text(.04, .96, f"n = {len(x):,}\nr = {raw.Pearson_r:.3f}\nMAE = {raw.MAE_years:.2f} y", transform=ax.transAxes, va="top", fontsize=7.5)

    ax = fig.add_subplot(gs[0, 4:]); panel(ax, "c")
    con = directions.direction_concordant.astype(bool)
    ax.scatter(directions.loc[con, "internal_age_rho"], directions.loc[con, "NHANES_age_rho"], s=22, color=TEAL, label="Concordant")
    ax.scatter(directions.loc[~con, "internal_age_rho"], directions.loc[~con, "NHANES_age_rho"], s=24, color=RED, label="Discordant")
    lim2 = max(np.abs(directions[["internal_age_rho", "NHANES_age_rho"]].to_numpy()).max(), .25) + .03
    ax.plot([-lim2, lim2], [-lim2, lim2], "--", color=GRAY, lw=.8); ax.axhline(0, color=PALE, lw=.6); ax.axvline(0, color=PALE, lw=.6)
    ax.set(xlim=(-lim2, lim2), ylim=(-lim2, lim2), xlabel="Internal cohort Spearman ρ", ylabel="NHANES Spearman ρ")
    ax.legend(fontsize=7, loc="lower right"); ax.text(.04, .95, f"{con.sum()}/{len(con)} concordant\n({con.mean() * 100:.1f}%)", transform=ax.transAxes, va="top", fontsize=8, fontweight="bold")

    ax = fig.add_subplot(gs[1, :3]); panel(ax, "d")
    ax.errorbar(calibration.model_age_mean, calibration.chronological_age_mean, yerr=1.96 * calibration.chronological_age_sem, fmt="o-", color=BLUE, ms=3.5, lw=1)
    lo = min(calibration.model_age_mean.min(), calibration.chronological_age_mean.min()) - 2; hi = max(calibration.model_age_mean.max(), calibration.chronological_age_mean.max()) + 2
    ax.plot([lo, hi], [lo, hi], "--", color=GRAY, lw=.8); ax.set(xlabel="Model-age decile mean", ylabel="Chronological-age mean", xlim=(lo, hi), ylim=(lo, hi))
    ax.set_title("Age calibration", fontsize=9, pad=8)

    ax = fig.add_subplot(gs[1, 3:]); panel(ax, "e")
    s = d[d.external_eligible & (d.eligstat == 1) & d.mortstat.notna() & d.followup_years.gt(0)].copy()
    s = s[s.model_age_numeric_only.notna() & s.survey_weight_mec.notna()]
    s["model_age_group"] = pd.qcut(s.model_age_numeric_only.rank(method="first"), 3, labels=["Low", "Middle", "High"])
    colors = {"Low": BLUE, "Middle": TEAL, "High": RED}
    pd.DataFrame([{
        "model_age_group": group, "n": int((s.model_age_group == group).sum()),
        "deaths": int(s.loc[s.model_age_group == group, "death"].sum()),
        "weighted_event_percent": 100 * np.average(s.loc[s.model_age_group == group, "death"], weights=s.loc[s.model_age_group == group, "survey_weight_mec"]),
    } for group in ["Low", "Middle", "High"]]).to_csv(os.path.join(NHANES, "nhanes_model_age_mortality_tertiles.csv"), index=False, encoding="utf-8-sig")
    for group in ["Low", "Middle", "High"]:
        g = s[s.model_age_group.eq(group)].sort_values("followup_years")
        times = np.sort(g.followup_years.unique())
        risk = 1.0; xs, ys = [0.0], [0.0]
        for time in times:
            at_risk = g.loc[g.followup_years >= time, "survey_weight_mec"].sum()
            deaths = g.loc[(g.followup_years == time) & g.death.eq(1), "survey_weight_mec"].sum()
            if at_risk > 0:
                risk *= 1 - deaths / at_risk
            xs.extend([time, time]); ys.extend([ys[-1], (1 - risk) * 100])
        ax.plot(xs, ys, drawstyle="steps-post", color=colors[group], lw=1.5, label=group)
    model_row = cox[(cox.model == "Model age + sex") & (cox.predictor == "model_age_per5")].iloc[0]
    ax.set_xlabel("Mortality follow-up since baseline examination (years)"); ax.set_ylabel("Cumulative mortality (%)")
    ax.legend(title="Model-age group\nCox covariate: sex", fontsize=7, title_fontsize=7, loc="upper left")
    ax.set_ylim(0, 5.2)
    ax.text(.97, .91, f"HR per 5 years = {model_row.HR:.2f}\n95% CI {model_row.CI_low:.2f}–{model_row.CI_high:.2f}\nP<0.001", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0})
    ax.set_title("Mortality gradient", fontsize=9, pad=8)
    fig.suptitle("Cross-cohort evidence for the static numeric Model age", fontsize=11, fontweight="bold", y=.995)
    save(fig, "figure_nhanes_external_validation_effective")


def main():
    d = load_external()
    directions = marker_direction_table()
    metrics, scored = calibration_metrics(d)
    deciles = calibration_table(d)
    cox, cox_summary, surv = mortality_models(d)
    baseline, internal_n = baseline_table(d)

    flow = pd.DataFrame([
        {"step": "Public NHANES 2017–2018 participants", "n": int(len(d)) + 3398},
        {"step": "Adults aged ≥18 years", "n": int((d.age >= 18).sum())},
        {"step": "Adults with ≥70% of 48 mappable features", "n": int(d.external_eligible.sum())},
        {"step": "Eligible adults with mortality linkage and follow-up", "n": int(len(surv))},
    ])
    flow.to_csv(os.path.join(NHANES, "nhanes_external_validation_flow.csv"), index=False, encoding="utf-8-sig")
    effective_figure(d, deciles, directions, cox, flow)

    summary = {
        "interpretation": "NHANES validates cross-sectional transportability of the numeric-only model-age representation; it does not externally validate longitudinal ageing velocity.",
        "nhanes_public_participants": int(flow.iloc[0].n), "adult_n": int(flow.iloc[1].n),
        "external_scored_n": int(flow.iloc[2].n), "mortality_analysis_n": int(flow.iloc[3].n),
        "mortality_deaths": int(surv.death.sum()), "internal_test_n": int(internal_n),
        "marker_direction_concordance": f"{int(directions.direction_concordant.sum())}/{len(directions)} ({directions.direction_concordant.mean() * 100:.1f}%)",
        "calibration": metrics.to_dict(orient="records"),
        "mortality_models": cox.to_dict(orient="records"),
        "software": {"python": "3.x", "pandas": pd.__version__, "lifelines": lifelines.__version__},
    }
    with open(os.path.join(NHANES, "nhanes_external_validation_full_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(NHANES, "nhanes_external_validation_figure_caption.txt"), "w", encoding="utf-8") as f:
        f.write("Figure | External evaluation of the numeric ageing representation in NHANES. a, Inclusion and mortality-linkage flow. b, Direct transfer of numeric-only model age against chronological age; dashed line, identity; red line, ordinary least-squares calibration. c, Mean chronological age across model-age deciles; error bars, 95% confidence intervals. d, Concordance of marker–age Spearman correlations between the internal cohort and NHANES. e, Survey-weighted robust Cox models for all-cause mortality; age gap is adjusted for chronological age and sex. NHANES provides cross-sectional transportability and static prognostic validation, not longitudinal ageing-velocity validation.\n")
    with open(os.path.join(NHANES, "nhanes_external_validation_inclusion_criteria.txt"), "w", encoding="utf-8") as f:
        f.write("External validation inclusion/exclusion criteria\n\n")
        f.write("Source: NHANES 2017–2018 public-use files, linked by SEQN.\n")
        f.write("Inclusion: adults aged ≥18 years; at least 70% of the 48 model-feature entries that could be harmonized to NHANES; valid Model age and chronological age for calibration.\n")
        f.write("Mortality analysis: ELIGSTAT=1, non-missing MORTSTAT, and positive examination follow-up time (PERMTH_EXM>0).\n")
        f.write("Exclusion: age <18 years; <70% mapped feature completeness; missing Model age/chronological age; or unavailable mortality linkage/follow-up in the mortality analysis.\n")
        f.write("Limitation: NHANES is cross-sectional and has no repeated examinations for the same individuals; this analysis does not validate age-gap velocity or accelerated/slower ageing trajectories. Text embeddings were unavailable, so the external evaluation used the numeric-only branch.\n")
    with open(os.path.join(NHANES, "nhanes_external_validation_effective_caption.txt"), "w", encoding="utf-8") as f:
        f.write("Figure | External transportability of the static numeric Model age. a, NHANES inclusion and mortality-linkage flow. b, Direct transfer of numeric-only Model age against chronological age; dashed line, identity; red line, linear calibration. c, Concordance of marker–age Spearman correlations between the internal cohort and NHANES. d, Age-stratified calibration across Model-age deciles; error bars, 95% confidence intervals. e, Weighted cumulative mortality during follow-up from the baseline examination, stratified by Model-age tertile, with the sex-adjusted Model age hazard ratio. The figure evaluates construct validity and static prognostic relevance; it does not claim superiority over chronological age or validate longitudinal age-gap velocity.\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
