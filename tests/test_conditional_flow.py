import numpy as np

from nfriskmodelling.models.conditional_flow import (
    build_context_target_pairs,
    conditional_log_likelihood,
    fit_conditional_flow,
    sample_next_returns,
)


def test_build_context_target_pairs_shape() -> None:
    returns = np.linspace(-0.02, 0.02, 40, dtype=np.float32)
    contexts, targets = build_context_target_pairs(returns, window_size=5)

    assert contexts.shape == (35, 5)
    assert targets.shape == (35,)


def test_fit_and_inference_shapes() -> None:
    rng = np.random.default_rng(7)
    returns = rng.normal(loc=0.0, scale=0.01, size=120).astype(np.float32)

    artifacts = fit_conditional_flow(
        returns,
        window_size=10,
        num_layers=2,
        hidden_features=24,
        num_blocks=1,
        num_bins=8,
        tail_bound=3.0,
        epochs=2,
        batch_size=32,
        show_progress=False,
    )

    ll = conditional_log_likelihood(
        artifacts.model,
        returns,
        window_size=artifacts.window_size,
        mean=artifacts.mean,
        std=artifacts.std,
    )
    assert ll.shape == (len(returns) - artifacts.window_size,)
    assert np.all(np.isfinite(ll))

    context = returns[-artifacts.window_size :]
    samples = sample_next_returns(
        artifacts.model,
        context,
        n_samples=16,
        mean=artifacts.mean,
        std=artifacts.std,
    )
    assert samples.shape == (1, 16)
    assert np.all(np.isfinite(samples))
