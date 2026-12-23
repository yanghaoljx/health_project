"""System-specific odds ratios among participants with recorded follow-up.

Use training slopes to scale each system. Each row of the separate outcomes
table represents one eligible participant for one disease after prespecified
follow-up, sex, prior-record and disease ascertainment rules are applied.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from statsmodels.stats.multitest import multipletests

from .model import SYSTEMS
from .prepare import private_directory


def analyse(train, pace, outcomes, min_events=20):
    def wide(table):
        use = table[table.system.isin(SYSTEMS)]
        return use.pivot(index="patient_key", columns="system", values="beta")[list(SYSTEMS)]

    ref = wide(train)
    means, sd = ref.mean(), ref.std()
    if (sd <= 0).any() or not np.isfinite(sd).all():
        raise ValueError("Training slopes must vary in all seven systems.")
    slopes = (wide(pace) - means) / sd
    fields = ["patient_key", "disease", "case", "baseline_age", "sex"]
    d = outcomes[fields].copy()
    if (d.empty or d.isna().any().any() or d.duplicated(fields[:2]).any()
            or not d.case.isin([0, 1]).all() or not d.sex.isin(["M", "F"]).all()
            or not np.isfinite(d.baseline_age).all()):
        raise ValueError("Supply one complete eligible record per participant and outcome.")
    d = d.join(slopes, on="patient_key", validate="many_to_one")
    if not np.isfinite(d[list(SYSTEMS)]).all().all():
        raise ValueError("Each eligible participant needs seven estimated slopes.")

    rows = []
    for disease, sub in d.groupby("disease", sort=False):
        y = sub.case.astype(int)
        for system in SYSTEMS:
            row = dict(disease=disease, system=system, n=len(y), events=int(y.sum()),
                       status="insufficient events or non-events", odds_ratio=np.nan,
                       ci_low=np.nan, ci_high=np.nan, p=np.nan)
            rows.append(row)
            if min(y.sum(), len(y) - y.sum()) < min_events:
                continue
            x = pd.DataFrame(dict(intercept=1.0, pace=sub[system],
                                  age=(sub.baseline_age - 50.0) / 10.0), index=sub.index)
            if sub.sex.nunique() > 1:
                x["female"] = sub.sex.eq("F").astype(float)
            row["status"] = "unstable fit"
            if np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
                continue
            try:
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter("always")
                    fit = sm.GLM(y, x, family=sm.families.Binomial()).fit(maxiter=100)
                b, se, p = fit.params["pace"], fit.bse["pace"], fit.pvalues["pace"]
                if (not fit.converged or se <= 0 or not np.isfinite([b, se, p]).all()
                        or any("separation" in str(w.message).lower() for w in notices)):
                    continue
                with np.errstate(over="raise"):
                    estimate, lo, hi = np.exp([b, b - 1.959964 * se, b + 1.959964 * se])
                row.update(status="estimated", odds_ratio=estimate, ci_low=lo, ci_high=hi, p=p)
            except (ValueError, np.linalg.LinAlgError, FloatingPointError, PerfectSeparationError):
                continue
    result = pd.DataFrame(rows)
    valid = result.p.notna()
    result["q_BH"] = np.nan
    if valid.any():
        result.loc[valid, "q_BH"] = multipletests(result.loc[valid, "p"], method="fdr_bh")[1]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-pace", required=True)
    parser.add_argument("--pace", nargs="+", required=True)
    parser.add_argument("--outcomes", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = private_directory(args.out)

    def load(path):
        return pd.read_csv(path, dtype={"patient_key": str})

    pace = pd.concat([load(path) for path in args.pace], ignore_index=True)
    results = analyse(load(args.train_pace), pace, load(args.outcomes))
    results.to_csv(out / "system_associations.csv", index=False)


if __name__ == "__main__":
    main()
