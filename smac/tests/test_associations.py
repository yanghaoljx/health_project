"""Exercise the association analysis with generated arrays only."""
import numpy as np
import pandas as pd
import pytest

from smac.associations import analyse
from smac.model import SYSTEMS


def test_association_family():
    rng = np.random.default_rng(37)
    n = 120
    keys = np.arange(n)
    pace = pd.DataFrame({"patient_key": np.repeat(keys, len(SYSTEMS)),
                         "system": np.tile(SYSTEMS, n),
                         "beta": rng.standard_normal(n * len(SYSTEMS))})
    table = pd.DataFrame(dict(patient_key=keys, baseline_age=rng.uniform(20, 80, n),
                              sex=rng.choice(["M", "F"], n), case=keys % 2, disease="A"))
    rare = table.assign(disease="B", case=(keys < 3).astype(int))
    out = analyse(pace, pace, pd.concat([table, rare], ignore_index=True))
    estimated = out.loc[out.disease == "A"]
    assert estimated.q_BH.between(0, 1).all()
    assert (estimated.ci_low < estimated.odds_ratio).all()
    assert (estimated.ci_high > estimated.odds_ratio).all()
    assert out.loc[out.disease == "B", "q_BH"].isna().all()
    with pytest.raises(ValueError):
        analyse(pace, pace, pd.concat([table, table]))
