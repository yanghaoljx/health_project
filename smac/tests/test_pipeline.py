"""Synthetic checks for training, indexing and longitudinal assessment."""
import unittest

import numpy as np
import pandas as pd
import torch

from smac.longitudinal import OUTPUTS, classify, predict_visits, slopes, thresholds
from smac.model import ReferenceClock, TEXT_DIM
from smac.prepare import FEATURES, baseline, eligible, fit_preprocessing, transform
from smac.train import fit


def synthetic(prefix):
    rng = np.random.default_rng(7)
    fields = [f for f in FEATURES if f not in
              {"甘油三酯", "非高密度脂蛋白胆固醇", "红细胞(高倍镜视野)", "白细胞(高倍镜视野)", "总胆汁酸"}]
    df = pd.DataFrame(rng.normal(size=(12, len(fields))), columns=fields)
    df["patient_key"] = [prefix + str(i // 3) for i in range(12)]
    df["age"] = [30 + i // 3 + 2 * (i % 3) for i in range(12)]
    df["visit_date"] = [f"{2000 + 2 * (i % 3)}-01-01" for i in range(12)]
    df["sex"] = np.repeat(["1", "2", None, "1"], 3)
    text = rng.normal(size=(len(df), TEXT_DIM)).astype(np.float32)
    return df, text


class TestPipeline(unittest.TestCase):
    def test_first_valid_and_embedding_alignment(self):
        self.assertEqual(len(FEATURES), 75)
        df, text = synthetic("x")
        df.loc[3, "visit_date"] = "invalid"
        first = baseline(eligible(df))
        self.assertEqual(first.index.tolist(), [0, 6, 9, 4])
        prep = fit_preprocessing(first)
        self.assertEqual(len(prep["features"]), 70)
        _, _, context, emb = transform(first, text, prep)
        self.assertEqual(context[:, 0].tolist(), [1, 0.5, 1, 0])
        self.assertEqual(context[:, 1].tolist(), [1, 0, 1, 1])
        np.testing.assert_allclose(emb[-1], text[4] / np.linalg.norm(text[4]), rtol=1e-5)

    def test_one_epoch(self):
        torch.set_num_threads(1)
        tr, x = synthetic("a")
        val, y = synthetic("b")
        training = eligible(tr), x
        with self.assertRaises(ValueError):
            fit(training, training, epochs=1)
        ck, history = fit(training, (eligible(val), y), epochs=1)
        self.assertTrue(np.isfinite(history.validation_MAE.iloc[0]))
        prep = ck["preprocessing"]
        model = ReferenceClock("multisystem", prep)
        model.load_state_dict(ck["state_dict"])
        visits = predict_visits(model, prep, *training)
        self.assertEqual(len(visits), 12)
        self.assertEqual(slopes(visits).beta.notna().sum(), 4 * len(OUTPUTS))

    def test_thresholds_and_intercept(self):
        df, _ = synthetic("x")
        df["time_years"] = np.arange(len(df)) % 3
        df["baseline_age"] = 31
        for k in OUTPUTS:
            df["model_age_" + k] = 30 + (np.arange(len(df)) // 3) * df.time_years
        pace = slopes(df)
        ref = thresholds(pace)
        df["model_age_global"] += 20
        np.testing.assert_allclose(slopes(df).beta, pace.beta)
        labels = classify(pace[pace.system == "global"], ref).pace_group_age_stratified
        self.assertEqual(labels.tolist(), ["Decelerated", "Typical", "Typical", "Accelerated"])
        self.assertTrue(slopes(df.iloc[:2]).beta.isna().all())


if __name__ == "__main__":
    unittest.main()
