"""Synthetic tests. All model states are randomly initialized and kept in memory."""

from io import BytesIO
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from smac.inference import Engine, OUTPUTS
from smac.model import ReferenceClock, SYSTEMS, TEXT_DIM, age_loss


def synthetic_prep():
    width = 10
    n = len(SYSTEMS) * width
    return {
        "features": [f"test_{i}" for i in range(n)],
        "groups": {name: list(range(i * width, (i + 1) * width))
                   for i, name in enumerate(SYSTEMS)},
        "text_dim": TEXT_DIM,
        "lower": [-1.0] * n,
        "upper": [1.0] * n,
        "median": [0.0] * n,
        "mean": [0.0] * n,
        "std": [1.0] * n,
        "age_mean": 0.0,
        "age_std": 1.0,
    }


def synthetic_checkpoint(variant):
    prep = synthetic_prep()
    model = ReferenceClock("multisystem", prep)
    stream = BytesIO()
    torch.save({
        "name": model.name,
        "ablation": variant,
        "preprocessing": prep,
        "state_dict": model.state_dict(),
    }, stream)
    stream.seek(0)
    return stream


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randn(8, 70)
        self.mask = torch.ones_like(self.x)
        self.mask[:, ::5] = 0
        self.context = torch.zeros(8, 2)
        self.text = F.normalize(torch.randn(8, TEXT_DIM), dim=1)

    def test_objective_and_gradients(self):
        model = ReferenceClock("multisystem", synthetic_prep())
        p, s, aux = model(self.x, self.mask, self.context, self.text)
        self.assertEqual(p.shape, (8,))
        self.assertEqual(s.shape, (8, len(SYSTEMS)))
        self.assertGreater(aux.item(), 0)
        target = torch.randn(8)
        loss = age_loss(p, s, aux, target)
        system_loss = torch.stack([F.huber_loss(a, target) for a in s.T]).mean()
        expected = F.huber_loss(p, target) + 0.3 * system_loss + aux
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_missing_measurements_and_no_text(self):
        model = ReferenceClock("multisystem", synthetic_prep()).eval()
        changed = self.x.masked_fill(self.mask == 0, 10.0)
        for variant in ("full", "no_text", "no_shared_specific"):
            model.ablation = variant
            pred = model(self.x, self.mask, self.context, self.text)
            other = -self.text if variant == "no_text" else self.text
            test = model(changed, self.mask, self.context, other)
            self.assertEqual(pred[2].item(), 0.0)
            torch.testing.assert_close(pred, test)

    def test_inference(self):
        engine = Engine(synthetic_checkpoint("full"), synthetic_checkpoint("no_text"))
        values = self.x[0].tolist()
        values[0] = None
        vector = self.text[0].numpy()
        first = engine.predict(values, "F", vector)
        self.assertEqual(tuple(first), OUTPUTS)
        self.assertEqual(first, engine.predict(values, "F", 2 * vector))
        self.assertEqual(tuple(engine.predict(values, None, None)), OUTPUTS)
        with self.assertRaises(TypeError):
            engine.predict(values, "F", vector, age=1)
        with self.assertRaises(ValueError):
            engine.predict([None] * len(values), "M", vector)
        with self.assertRaises(ValueError):
            engine.predict(values, "M", np.zeros(TEXT_DIM))

    def test_explicit_model_choice(self):
        full = Engine(synthetic_checkpoint("full"))
        no_text = Engine(None, synthetic_checkpoint("no_text"))
        with self.assertRaises(ValueError):
            full.predict(self.x[0].tolist(), "F", None)
        with self.assertRaises(ValueError):
            no_text.predict(self.x[0].tolist(), "M", self.text[0].numpy())
        with self.assertRaises(ValueError):
            Engine(synthetic_checkpoint("no_text"))


if __name__ == "__main__":
    unittest.main()
