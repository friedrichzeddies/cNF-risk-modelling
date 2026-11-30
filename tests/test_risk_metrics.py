import numpy as np
import pytest

from nfriskmodelling.risk import (
    christoffersen_test,
    expected_shortfall,
    kupiec_test,
    value_at_risk,
    violation_rate,
)


def test_var_es_on_known_distribution() -> None:
    rng = np.random.default_rng(0)
    samples = rng.normal(0.0, 0.01, size=200_000)
    var = value_at_risk(samples, alpha=0.05)
    es = expected_shortfall(samples, alpha=0.05)
    # For N(0, 1%) the 5% loss quantile is ~1.645%.
    assert var == pytest.approx(0.01645, abs=2e-4)
    # ES of N(0, sigma) at 5% is phi(1.645)/0.05 * sigma ~= 2.063 * sigma.
    assert es == pytest.approx(0.02063, abs=3e-4)
    assert es > var


def test_violation_rate_target() -> None:
    rng = np.random.default_rng(1)
    returns = rng.normal(0.0, 0.01, size=50_000)
    var = np.full(returns.size, 0.01645)
    rate = violation_rate(returns, var, alpha=0.05)
    assert rate == pytest.approx(0.05, abs=0.005)


def test_kupiec_test_well_calibrated() -> None:
    rng = np.random.default_rng(2)
    returns = rng.normal(0.0, 0.01, size=20_000)
    var = np.full(returns.size, 0.01645)
    res = kupiec_test(returns, var, alpha=0.05)
    assert res["p_value"] > 0.01  # should not reject calibration


def test_kupiec_test_miscalibrated() -> None:
    rng = np.random.default_rng(3)
    returns = rng.normal(0.0, 0.01, size=20_000)
    var = np.full(returns.size, 0.005)  # far too small -> many violations
    res = kupiec_test(returns, var, alpha=0.05)
    assert res["rate"] > 0.2
    assert res["p_value"] < 1e-10


def test_christoffersen_independent_violations() -> None:
    rng = np.random.default_rng(4)
    returns = rng.normal(0.0, 0.01, size=20_000)
    var = np.full(returns.size, 0.01645)
    res = christoffersen_test(returns, var)
    assert res["p_value"] > 0.01


def test_christoffersen_no_consecutive_violations_no_nan() -> None:
    # Violations spaced out so n11 == 0: must not produce NaN (0 * log 0).
    returns = np.zeros(100)
    returns[::10] = -1.0  # isolated violations only
    var = np.full(100, 0.5)
    res = christoffersen_test(returns, var)
    assert np.isfinite(res["lr_stat"])
    assert 0.0 <= res["p_value"] <= 1.0


def test_invalid_alpha_rejected() -> None:
    with pytest.raises(ValueError, match="alpha"):
        value_at_risk(np.array([0.0, 1.0]), alpha=1.5)
