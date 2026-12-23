"""Read ordered exam rows and fit numerical preprocessing on training baselines."""
from pathlib import Path

import numpy as np
import pandas as pd

from .model import TEXT_DIM

# Original dictionary keys. These are measurement names, never patient values.
CANDIDATES = {
    'metabolic': ['葡萄糖', '糖化血红蛋白A1c', '糖化白蛋白', '糖化白蛋白值(GA)', '甘油三脂', '甘油三酯', '胆固醇', '低密度脂蛋白', '高密度脂蛋白', '非高密度脂蛋白胆固醇', '促甲状腺刺激激素', '游离三碘甲状腺原氨酸', '游离甲状腺素', '三碘甲状腺原氨酸', '甲状腺素'],
    'cardiovascular': ['收缩压', '舒张压', '心率', '同型半胱氨酸(Hcy)', '肌酸激酶', '羟丁酸脱氢酶'],
    'kidney': ['肌酐', '胱抑素C', '尿素', '尿酸', '比重', '酸碱度', '电导率', '上皮细胞', '病理管型', '管型', '红细胞', '白细胞', '细菌', '红细胞(高倍镜视野)', '白细胞(高倍镜视野)'],
    'liver': ['丙氨酸氨基转移酶', '门冬氨酸氨转移酶', 'AST/ALT', '谷氨酰转肽酶', '碱性磷酸酶', '总胆红素', '直接胆红素', '间接胆红素', '总蛋白', '白蛋白', '球蛋白', '白球比例', '总胆汁酸'],
    'inflammation': ['白细胞计数', '中性分叶核粒细胞百分率', '中性分叶核粒细胞绝对值', '淋巴细胞百分率', '淋巴细胞绝对值', '单核细胞百分率', '单核细胞绝对值', '嗜酸性粒细胞百分率', '嗜酸细胞绝对值', '嗜碱性粒细胞百分率', '嗜碱细胞绝对值'],
    'hematology': ['红细胞计数', '血红蛋白', '红细胞压积', '平均红细胞体积', '平均红细胞HGB含量', '平均红细胞HGB浓度', 'RBC分布宽度CV', 'RBC分布宽度SD', '血小板计数'],
    'body_function': ['身高', '体重', '体重指数', '腰围', '臀围', '腰臀比'],
}
FEATURES = [f for names in CANDIDATES.values() for f in names]
META = ["patient_key", "visit_date", "age", "sex"]


def private_directory(path):
    """Keep generated data, fitted statistics and weights outside the source tree."""
    path = Path(path).expanduser().resolve()
    repo = Path(__file__).resolve().parents[1]
    if path == repo or repo in path.parents:
        raise ValueError("Choose a private output directory outside this repository.")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return path


def eligible(frame):
    """Keep the original row index for alignment with the supplied embeddings."""
    df = frame.reindex(columns=META + FEATURES).copy()
    df["visit_date"] = pd.to_datetime(df.visit_date, errors="coerce")
    df["age"] = pd.to_numeric(df.age, errors="coerce")
    numeric = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df[FEATURES] = numeric.replace([np.inf, -np.inf], np.nan)
    valid = df.patient_key.notna() & df.visit_date.notna() & df.age.between(18, 110)
    valid &= df[FEATURES].notna().sum(axis=1).ge(5)
    return df.loc[valid].sort_values("visit_date", kind="stable")


def read_split(paths, no_text=False):
    """Each row of the NPY corresponds to one CSV record before filtering."""
    csv_path, embedding_path = paths
    df = pd.read_csv(csv_path, dtype={"patient_key": str, "sex": str},
                     usecols=lambda c: c in META + FEATURES, low_memory=False)
    if not set(META).issubset(df):
        raise ValueError("Required columns are patient_key, visit_date, age, sex.")
    embedding = None
    if not no_text:
        embedding = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
        if embedding.shape != (len(df), TEXT_DIM) or embedding.dtype.kind != "f":
            raise ValueError(f"Expected one floating-point {TEXT_DIM}-vector per input row.")
    visits = eligible(df)
    if visits.empty:
        raise ValueError("No eligible examinations in this split.")
    return visits, embedding


def baseline(visits):
    return visits.drop_duplicates("patient_key", keep="first")


def fit_preprocessing(first):
    if first.patient_key.duplicated().any() or first.age.nunique() < 2:
        raise ValueError("Supply one eligible training row per participant with varying ages.")
    raw = first[FEATURES]
    keep = (raw.notna().mean() >= 0.05) & (raw.nunique() > 1)
    features = raw.columns[keep].tolist()
    groups = {k: [features.index(f) for f in fs if f in features]
              for k, fs in CANDIDATES.items()}
    if not all(groups.values()):
        raise ValueError("Each system needs a retained non-constant training feature.")
    raw = raw[features]
    lower, upper = raw.quantile(0.005), raw.quantile(0.995)
    clipped = raw.clip(lower, upper, axis=1)
    median = clipped.median()
    filled = clipped.fillna(median)
    return dict(features=features, groups=groups, text_dim=TEXT_DIM,
                lower=lower.tolist(), upper=upper.tolist(), median=median.tolist(),
                mean=filled.mean().tolist(), std=filled.std().clip(lower=1e-6).tolist(),
                age_mean=float(first.age.mean()), age_std=float(first.age.std()),
                dropped_low_coverage_or_constant=keep.index[~keep].tolist(),
                coverage_threshold=0.05)


def transform(visits, embedding, prep):
    features = prep["features"]
    p = {k: pd.Series(prep[k], index=features)
         for k in ("lower", "upper", "median", "mean", "std")}
    raw = visits[features]
    mask = raw.notna().to_numpy(dtype=np.float32)
    values = raw.clip(p["lower"], p["upper"], axis=1).fillna(p["median"])
    x = ((values - p["mean"]) / p["std"]).to_numpy(dtype=np.float32)
    sex = visits.sex.astype(str).map({"男": 1., "女": 0., "1": 1., "2": 0.})
    context = np.column_stack([sex.fillna(0.5), sex.notna()]).astype(np.float32)
    if embedding is None:
        text = np.zeros((len(visits), TEXT_DIM), dtype=np.float32)
    else:
        text = np.array(embedding[visits.index.to_numpy()], dtype=np.float32, copy=True)
        norms = np.linalg.norm(text, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError("The full model requires finite nonzero visit embeddings.")
        text /= norms
    return x, mask, context, text
