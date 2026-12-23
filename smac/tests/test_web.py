"""Offline checks for the local Flask prototype, using only generated inputs."""

import os
import unittest
from unittest.mock import Mock, patch

# Keep the test independent of any local checkpoint or report encoder.
with patch.dict(os.environ, {
    "SMAC_FULL_CHECKPOINT": "",
    "SMAC_NO_TEXT_CHECKPOINT": "",
    "SMAC_QWEN_DIR": "",
}):
    from smac.web import server


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = server.app.test_client()
        self.request = dict(sex=None, values=list(range(70)), mode="no_text", report=None)
        self.headers = {"X-SMAC": "local"}

    def submit(self, **changes):
        return self.client.post("/api/predict", headers=self.headers,
                                json={**self.request, **changes})

    @patch.object(server, "engine", None)
    def test_preview(self):
        with self.client.get("/") as page:
            self.assertEqual(page.status_code, 200)
        response = self.client.get("/api/schema")
        schema = response.get_json()
        self.assertEqual(len(schema["fields"]), 70)
        self.assertEqual(len(schema["groups"]), 7)
        self.assertEqual(set(schema), {"fields", "groups", "ready", "full", "no_text", "encoder"})
        self.assertFalse(any(schema[k] for k in ("ready", "full", "no_text", "encoder")))
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertEqual(self.submit().status_code, 503)

    def test_local_only(self):
        self.assertEqual(self.client.get("/site/server.py").status_code, 404)
        self.assertEqual(self.client.post("/api/predict", json=self.request).status_code, 403)
        cross_site = {**self.headers, "Origin": "https://invalid.test"}
        self.assertEqual(self.client.post("/api/predict", headers=cross_site,
                                          json=self.request).status_code, 403)

    def test_age_and_invalid_inputs_never_reach_model(self):
        model = Mock(has_full=True, has_no_text=True)
        with patch.object(server, "engine", model), patch.object(server.encoder, "encode") as encode:
            for field in ("age", "chronological_age", "visit_date"):
                self.assertEqual(self.submit(**{field: None}).status_code, 400)
            self.assertEqual(self.submit(values=[None] * 70).status_code, 400)
            self.assertEqual(self.submit(mode="vector", report=[0] * 2560).status_code, 400)
            self.assertEqual(self.submit(mode="text", report="age " + str(1)).status_code, 400)
            model.predict.assert_not_called()
            encode.assert_not_called()

    def test_explicit_model_choice(self):
        model = Mock(has_full=True, has_no_text=True)
        model.predict.return_value = dict.fromkeys(["global", *server.GROUPS], 0.0)
        with patch.object(server, "engine", model):
            response = self.submit()
            self.assertEqual(len(response.get_json()["ages"]), 8)
            model.predict.assert_called_once_with(self.request["values"], None, None)
            vector = list(range(2560))
            self.assertEqual(self.submit(mode="vector", report=vector).status_code, 200)
            model.predict.assert_called_with(self.request["values"], None, vector)
            model.has_no_text = False
            self.assertEqual(self.submit().status_code, 400)
            self.assertEqual(model.predict.call_count, 2)


if __name__ == "__main__":
    unittest.main()
