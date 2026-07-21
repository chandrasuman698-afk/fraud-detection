import math

import numpy as np
import pytest

from mine_rel_calc.mle import WeibullMLE, fit_weibull_mle


def _sample_weibull(beta, eta, n, seed):
    rng = np.random.default_rng(seed)
    return eta * rng.weibull(beta, size=n)


@pytest.mark.parametrize("seed", range(45))
def test_vectorized_mle_converges_for_regular_data(seed):
    beta_true = 1.45 + 0.03 * (seed % 5)
    eta_true = 80.0 + seed
    x = _sample_weibull(beta_true, eta_true, 180, seed)
    censored = np.zeros_like(x, dtype=bool)
    censored[::9] = True
    x[censored] = np.minimum(x[censored] * 1.2, np.quantile(x, 0.88))

    fit = fit_weibull_mle(x, censored, initial_beta=1.6, initial_eta=np.median(x))

    assert isinstance(fit, WeibullMLE)
    assert math.isfinite(fit.log_likelihood)
    assert fit.beta > 0
    assert fit.eta > 0
    assert fit.n_iter < 500


def test_mle_estimates_are_reasonable_without_censoring():
    x = _sample_weibull(beta=2.0, eta=125.0, n=500, seed=2024)
    censored = np.zeros_like(x, dtype=bool)

    fit = fit_weibull_mle(x, censored, initial_beta=1.8, initial_eta=120.0)

    assert fit.beta == pytest.approx(2.0, rel=0.16)
    assert fit.eta == pytest.approx(125.0, rel=0.12)


def test_zero_censored_values_are_safe_when_beta_is_above_one():
    x = np.array([0.0, 0.0, 34.0, 42.0, 55.0, 73.0, 91.0, 118.0, 144.0, 171.0])
    censored = np.array([True, True, False, False, False, False, False, False, False, False])

    fit = fit_weibull_mle(x, censored, initial_beta=1.4, initial_eta=90.0)

    assert fit.beta > 1.0
    assert fit.eta > 0.0


def test_censored_zero_regression_mine_pumps_low_shape():
    x = np.array([0.0, 0.19, 0.33, 0.71, 1.82, 4.5, 9.4, 17.8, 41.5, 88.0, 133.0])
    censored = np.array([True, False, False, False, False, False, False, True, False, True, False])

    fit = fit_weibull_mle(x, censored, initial_beta=0.62, initial_eta=12.0)

    assert fit.beta == pytest.approx(0.4473, rel=0.08)
    assert fit.eta == pytest.approx(24.04, rel=0.12)


def test_censored_zero_regression_haul_trucks_low_shape():
    x = np.array([0.0, 0.05, 0.14, 0.26, 0.61, 1.4, 3.8, 8.6, 19.0, 47.0, 109.0, 211.0])
    censored = np.array([True, False, False, False, False, False, False, False, True, False, True, False])

    fit = fit_weibull_mle(x, censored, initial_beta=0.48, initial_eta=8.0)

    assert fit.beta == pytest.approx(0.3646, rel=0.08)
    assert fit.eta == pytest.approx(19.91, rel=0.12)


def test_censored_zero_regression_conveyor_low_shape():
    x = np.array([0.0, 0.08, 0.22, 0.57, 1.1, 2.9, 6.7, 15.0, 34.0, 77.0, 160.0])
    censored = np.array([True, False, False, False, False, True, False, False, True, False, False])

    fit = fit_weibull_mle(x, censored, initial_beta=0.55, initial_eta=10.0)

    assert fit.beta == pytest.approx(0.4393, rel=0.08)
    assert fit.eta == pytest.approx(21.20, rel=0.12)
