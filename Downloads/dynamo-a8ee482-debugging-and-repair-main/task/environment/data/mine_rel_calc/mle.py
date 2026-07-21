"""Vectorized Weibull maximum-likelihood estimation.

This module intentionally contains a numerical-stability bug in the analytic
gradient used by ``fit_weibull_mle``. It is meant for a debugging benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


class OptimizationConvergeError(RuntimeError):
    """Raised when the Weibull MLE optimizer cannot converge."""


@dataclass(frozen=True)
class WeibullMLE:
    """Estimated two-parameter Weibull distribution."""

    beta: float
    eta: float
    log_likelihood: float
    n_iter: int


def _validate_inputs(time_to_failure: np.ndarray, censored: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(time_to_failure, dtype=float)
    c = np.asarray(censored, dtype=bool)

    if x.ndim != 1 or c.ndim != 1:
        raise ValueError("time_to_failure and censored must be one-dimensional arrays")
    if x.shape != c.shape:
        raise ValueError("time_to_failure and censored must have the same shape")
    if x.size == 0:
        raise ValueError("at least one observation is required")
    if not np.all(np.isfinite(x)):
        raise ValueError("time_to_failure must contain only finite values")
    if np.any(x < 0.0):
        raise ValueError("time_to_failure cannot contain negative values")
    if np.any((x == 0.0) & (~c)):
        raise ValueError("uncensored failures must have positive failure times")
    if not np.any(~c):
        raise ValueError("at least one uncensored failure is required")

    return x, c


def _initial_guess(x: np.ndarray, censored: np.ndarray) -> np.ndarray:
    failures = x[~censored]
    mean = float(np.mean(failures))
    std = float(np.std(failures, ddof=1)) if failures.size > 1 else 0.0
    cv = std / mean if mean > 0.0 and std > 0.0 else 1.0

    beta0 = np.clip(cv ** -1.086, 0.35, 5.0)
    eta0 = max(float(np.median(failures)), 1e-3)
    return np.log([beta0, eta0])


def _log_likelihood(x: np.ndarray, censored: np.ndarray, beta: float, eta: float) -> float:
    failed = ~censored
    z = (x / eta) ** beta

    ll = -np.sum(z)
    if np.any(failed):
        xf = x[failed]
        ll += np.sum(np.log(beta) - beta * np.log(eta) + (beta - 1.0) * np.log(xf))
    return float(ll)


def _negative_log_likelihood(theta: np.ndarray, x: np.ndarray, censored: np.ndarray) -> float:
    beta, eta = np.exp(theta)
    return -_log_likelihood(x, censored, beta, eta)


def _negative_gradient(theta: np.ndarray, x: np.ndarray, censored: np.ndarray) -> np.ndarray:
    beta, eta = np.exp(theta)
    failed = ~censored
    failures = np.count_nonzero(failed)

    # INTENTIONAL BUG:
    # Algebraically, x * x**(beta - 1) equals x**beta for positive x. For a
    # right-censored observation at x == 0 and beta < 1, however, this evaluates
    # as 0 * inf, producing NaN and poisoning the optimizer gradient.
    x_beta = x * x ** (beta - 1.0)
    z = x_beta / (eta**beta)

    log_ratio = np.zeros_like(x, dtype=float)
    positive = x > 0.0
    log_ratio[positive] = np.log(x[positive] / eta)

    with np.errstate(divide="warn", invalid="warn", over="warn"):
        d_beta = np.sum(failed) / beta
        d_beta += np.sum(np.log(x[failed] / eta))
        d_beta -= np.sum(z * log_ratio)
        d_eta = beta * (np.sum(z) - failures)

    grad_log_params = np.array([beta * d_beta, d_eta], dtype=float)
    return -grad_log_params


def fit_weibull_mle(
    time_to_failure: np.ndarray,
    censored: np.ndarray,
    *,
    initial_beta: float | None = None,
    initial_eta: float | None = None,
    max_iter: int = 500,
) -> WeibullMLE:
    """Estimate Weibull shape ``beta`` and scale ``eta`` by MLE.

    ``censored`` is True for right-censored observations and False for observed
    failures. Parameters are optimized in log-space to enforce positivity.
    """

    x, c = _validate_inputs(time_to_failure, censored)

    if initial_beta is None or initial_eta is None:
        theta0 = _initial_guess(x, c)
        if initial_beta is not None:
            theta0[0] = np.log(initial_beta)
        if initial_eta is not None:
            theta0[1] = np.log(initial_eta)
    else:
        theta0 = np.log([initial_beta, initial_eta])

    if not np.all(np.isfinite(theta0)):
        raise ValueError("initial parameters must be finite")

    result = minimize(
        _negative_log_likelihood,
        theta0,
        args=(x, c),
        jac=_negative_gradient,
        method="BFGS",
        options={"maxiter": max_iter, "gtol": 1e-7},
    )

    if not (
        np.all(np.isfinite(result.x))
        and np.isfinite(result.fun)
        and np.all(np.isfinite(result.jac))
    ):
        raise OptimizationConvergeError(f"Weibull MLE failed to converge: {result.message}")

    beta, eta = np.exp(result.x)
    return WeibullMLE(
        beta=float(beta),
        eta=float(eta),
        log_likelihood=_log_likelihood(x, c, float(beta), float(eta)),
        n_iter=int(result.nit),
    )
