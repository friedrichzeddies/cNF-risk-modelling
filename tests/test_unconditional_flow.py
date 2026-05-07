import numpy as np
import pytest

from nfriskmodelling.models.unconditional_flow import (
    build_unconditional_flow,
    log_likelihood,
    prepare_returns_tensor,
    sample_returns,
)


def test_prepare_returns_tensor_standardizes_to_near_unit_scale() -> None:
    returns = np.array([0.01, -0.02, 0.015, 0.005, -0.01], dtype=np.float32)
    x, mean, std = prepare_returns_tensor(returns, standardize=True)

    assert x.shape == (5, 1)
    assert np.isfinite(mean)
    assert std > 0
    assert float(x.mean()) == pytest.approx(0.0, abs=1e-6)
    assert float(x.std(unbiased=False)) == pytest.approx(1.0, abs=1e-5)


def test_prepare_returns_tensor_rejects_all_non_finite() -> None:
    with pytest.raises(ValueError, match="No finite returns"):
        prepare_returns_tensor([np.nan, np.inf, -np.inf])


def test_prepare_returns_tensor_rejects_near_zero_std_when_standardizing() -> None:
    with pytest.raises(ValueError, match="standard deviation"):
        prepare_returns_tensor([0.1, 0.1, 0.1], standardize=True)


def test_build_and_density_helpers_return_expected_shapes() -> None:
    model = build_unconditional_flow(num_layers=2, hidden_features=16, num_blocks=1)
    returns = np.array([0.01, -0.02, 0.015, 0.005], dtype=np.float32)

    ll = log_likelihood(model, returns, mean=0.0, std=1.0)
    sim = sample_returns(model, n_samples=32, mean=0.0, std=1.0)

    assert ll.shape == (4,)
    assert np.all(np.isfinite(ll))
    assert sim.shape == (32,)
    assert np.all(np.isfinite(sim))
