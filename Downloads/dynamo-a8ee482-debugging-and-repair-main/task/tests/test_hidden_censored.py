import numpy as np
import pytest

from mine_rel_calc.mle import fit_weibull_mle


def test_hidden_zero_censored_crusher_startup_profile():
    x = np.array([0.0, 0.11, 0.29, 0.46, 0.95, 2.1, 5.6, 13.7, 28.0, 64.0, 142.0, 305.0])
    censored = np.array([True, False, False, False, True, False, False, False, True, False, True, False])

    fit = fit_weibull_mle(x, censored, initial_beta=0.52, initial_eta=11.0)

    assert fit.beta == pytest.approx(0.3954, rel=0.08)
    assert fit.eta == pytest.approx(40.26, rel=0.12)


def test_hidden_zero_censored_dewatering_fleet_profile():
    x = np.array([0.0, 0.04, 0.09, 0.18, 0.39, 0.84, 1.9, 4.6, 11.2, 27.5, 68.0, 151.0])
    censored = np.array([True, False, False, False, False, False, True, False, False, True, False, False])

    fit = fit_weibull_mle(x, censored, initial_beta=0.43, initial_eta=5.0)

    assert fit.beta == pytest.approx(0.3886, rel=0.08)
    assert fit.eta == pytest.approx(12.85, rel=0.12)


def test_hidden_zero_censored_drill_string_profile():
    x = np.array([0.0, 0.16, 0.37, 0.74, 1.6, 3.4, 7.2, 16.8, 39.5, 91.0, 205.0])
    censored = np.array([True, False, False, True, False, False, False, True, False, True, False])

    fit = fit_weibull_mle(x, censored, initial_beta=0.58, initial_eta=14.0)

    assert fit.beta == pytest.approx(0.4436, rel=0.08)
    assert fit.eta == pytest.approx(35.07, rel=0.12)
