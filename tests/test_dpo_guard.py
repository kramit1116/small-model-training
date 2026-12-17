"""The DPO finite-gradient guard needs no torch."""

import pytest

from smt.train_dpo import assert_finite


def test_nan_gradients_stop_the_run():
    assert_finite([{"step": 1, "grad_norm": 0.7}, {"step": 2}])
    with pytest.raises(SystemExit, match="not finite at steps \\[2\\]"):
        assert_finite([{"step": 1, "grad_norm": 0.7}, {"step": 2, "grad_norm": float("nan")}])
