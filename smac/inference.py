"""Single-examination inference with user-supplied, trusted local checkpoints."""

import math
from numbers import Real

import numpy as np
import torch

from .model import ReferenceClock, SYSTEMS, TEXT_DIM


OUTPUTS = ("global", *SYSTEMS)
CONTEXT = {"M": (1.0, 1.0), "F": (0.0, 1.0), None: (0.5, 0.0)}


def _load_model(path, variant):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["name"], checkpoint["ablation"]) != ("multisystem", variant):
        raise ValueError("Checkpoint does not match the requested S-MAC variant.")
    prep = checkpoint["preprocessing"]
    model = ReferenceClock("multisystem", prep)
    model.ablation = variant
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.requires_grad_(False)
    model.eval()
    return model, prep


def _unit_embedding(embedding):
    raw = np.asarray(embedding)
    if raw.shape != (TEXT_DIM,) or raw.dtype.kind not in "iuf":
        raise ValueError("Expected a one-dimensional report vector of length 2,560.")
    vector = raw.astype(np.float32, copy=True)[None, :]
    norm = np.linalg.norm(vector, axis=1, keepdims=True)
    if not np.isfinite(norm[0, 0]) or norm[0, 0] <= 0:
        raise ValueError("The report vector must be finite and nonzero.")
    vector /= norm
    return vector


class Engine:
    """Run a full model, a separately fitted no-text model, or both.

    Pass None for an unavailable checkpoint. The ordering and preprocessing
    of the numerical inputs are loaded from the checkpoint. All arrays used
    for an individual prediction are local to that call.
    """

    def __init__(self, full_path, no_text_path=None):
        self.has_full = full_path is not None
        self.has_no_text = no_text_path is not None
        if not (self.has_full or self.has_no_text):
            raise ValueError("Provide at least one trusted S-MAC checkpoint.")
        if self.has_full:
            self._full, prep = _load_model(full_path, "full")
        if self.has_no_text:
            self._no_text, other = _load_model(no_text_path, "no_text")
            if self.has_full and prep != other:
                raise ValueError("The two models must use identical preprocessing.")
            prep = other

        self.features = list(prep["features"])
        self.groups = {key: list(ids) for key, ids in prep["groups"].items()}
        self._lower, self._upper, self._median, self._mean, self._std = (
            np.asarray(prep[k], dtype=np.float64)
            for k in ("lower", "upper", "median", "mean", "std")
        )
        self._age_mean, self._age_std = prep["age_mean"], prep["age_std"]

    @torch.inference_mode()
    def predict(self, values, sex, embedding):
        """Estimate unanchored ages. Pass None for missing measurements.

        Sex is 'M', 'F' or None. Passing None for the report embedding
        explicitly requests the separately trained no-text model.
        """
        if len(values) != len(self.features) or any(
            v is not None and (isinstance(v, bool) or not isinstance(v, Real)
                               or not math.isfinite(v))
            for v in values
        ):
            raise ValueError("Provide one finite value or null per checkpoint feature.")
        if sex not in CONTEXT:
            raise ValueError("Sex must be M, F or null.")
        raw = np.asarray(values, dtype=np.float64)
        valid = np.isfinite(raw)
        if valid.sum() < 5:
            raise ValueError("Enter at least five clinical measurements.")
        clipped = np.clip(raw, self._lower, self._upper)
        filled = np.where(valid, clipped, self._median)
        x = ((filled - self._mean) / self._std).astype(np.float32)[None, :]
        mask = valid.astype(np.float32)[None, :]
        context = np.asarray([CONTEXT[sex]], dtype=np.float32)
        if embedding is None:
            if not self.has_no_text:
                raise ValueError("Supply a report vector or load a no-text checkpoint.")
            model = self._no_text
            vector = np.zeros((1, TEXT_DIM), dtype=np.float32)
        else:
            if not self.has_full:
                raise ValueError("Report vectors require the full model.")
            model = self._full
            vector = _unit_embedding(embedding)
        body, systems, _ = model(*(torch.from_numpy(a) for a in (x, mask, context, vector)))
        standardized = np.column_stack([body.numpy(), systems.numpy()])
        ages = standardized[0] * self._age_std + self._age_mean
        if not np.isfinite(ages).all():
            raise ArithmeticError("Model output is not finite.")
        return dict(zip(OUTPUTS, ages.tolist()))
