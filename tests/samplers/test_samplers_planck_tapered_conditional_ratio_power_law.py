"""Tests for the Planck-tapered conditional mass-ratio sampler."""

from __future__ import annotations

import jax
import numpy as np
from scipy import stats

from gwmock_pop.samplers.planck_tapered_conditional_ratio_power_law import planck_tapered_conditional_ratio_power_law


def test_one_denominator_draws_every_sample_from_its_distribution() -> None:
    """With a narrow taper the ratios follow a power law from numerator_minimum / denominator to 1."""
    samples = np.asarray(
        planck_tapered_conditional_ratio_power_law(
            key=jax.random.PRNGKey(1),
            n_samples=5000,
            denominator=jax.numpy.asarray(50.0),
            beta=2.0,
            numerator_minimum=5.0,
            taper_range=0.01,
            minimum=0.0,
            maximum=1.0,
            n_grids=20000,
        )
    )

    assert samples.shape == (5000,)
    lowest = 5.0 / 50.0

    def cdf(ratio: np.ndarray) -> np.ndarray:
        return (np.clip(ratio, lowest, 1.0) ** 3 - lowest**3) / (1.0 - lowest**3)

    assert stats.kstest(samples, cdf).pvalue > 0.01
