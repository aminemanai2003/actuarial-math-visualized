"""Small, deterministic Lee-Carter implementation used by the animation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class LeeCarterFit:
    ages: FloatArray
    years: FloatArray
    a_x: FloatArray
    b_x: FloatArray
    k_t: FloatArray
    observed_log_rates: FloatArray
    fitted_log_rates: FloatArray

    def mortality_curve(self, k_value: float) -> FloatArray:
        return np.exp(self.a_x + self.b_x * k_value)


def illustrative_surface(seed: int = 42) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return a plausible synthetic mortality surface for an educational animation."""
    ages = np.arange(20, 101, dtype=float)
    years = np.arange(1960, 2021, dtype=float)

    a_x = -10.25 + 0.112 * (ages - 20)
    a_x -= 0.18 * np.exp(-((ages - 28) / 9) ** 2)

    b_x = 0.72 + 0.30 * np.exp(-((ages - 55) / 22) ** 2)
    b_x += 0.12 * np.exp(-((ages - 86) / 11) ** 2)

    centered_years = years - years.mean()
    k_t = -0.0185 * centered_years + 0.045 * np.sin(centered_years / 5.5)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 0.018, size=(ages.size, years.size))
    mild_structure = 0.012 * np.sin((ages[:, None] + years[None, :]) / 8.0)
    log_rates = a_x[:, None] + b_x[:, None] * k_t[None, :] + mild_structure + noise
    return ages, years, log_rates


def fit_lee_carter(
    ages: FloatArray,
    years: FloatArray,
    log_rates: FloatArray,
) -> LeeCarterFit:
    """Fit the rank-one Lee-Carter decomposition with standard constraints."""
    if log_rates.shape != (ages.size, years.size):
        raise ValueError("log_rates must have shape (number of ages, number of years)")
    if not np.isfinite(log_rates).all():
        raise ValueError("log_rates must contain only finite values")

    a_x = log_rates.mean(axis=1)
    centered = log_rates - a_x[:, None]
    u, singular_values, vt = np.linalg.svd(centered, full_matrices=False)

    b_raw = u[:, 0]
    k_raw = singular_values[0] * vt[0]
    if b_raw.sum() < 0:
        b_raw = -b_raw
        k_raw = -k_raw

    scale = b_raw.sum()
    if np.isclose(scale, 0.0):
        raise ValueError("the first singular vector cannot satisfy sum(b_x) = 1")

    b_x = b_raw / scale
    k_t = k_raw * scale
    k_mean = float(k_t.mean())
    a_x = a_x + b_x * k_mean
    k_t = k_t - k_mean

    fitted = a_x[:, None] + b_x[:, None] * k_t[None, :]
    return LeeCarterFit(
        ages=ages.copy(),
        years=years.copy(),
        a_x=a_x,
        b_x=b_x,
        k_t=k_t,
        observed_log_rates=log_rates.copy(),
        fitted_log_rates=fitted,
    )


def forecast_period_index(
    years: FloatArray,
    k_t: FloatArray,
    horizon: int = 20,
    lookback: int = 25,
) -> tuple[FloatArray, FloatArray]:
    """Forecast k_t with a transparent linear drift over the recent history."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if years.size != k_t.size:
        raise ValueError("years and k_t must have equal length")

    window = min(max(lookback, 2), years.size)
    slope, intercept = np.polyfit(years[-window:], k_t[-window:], 1)
    future_years = np.arange(years[-1] + 1, years[-1] + horizon + 1, dtype=float)
    future_k = slope * future_years + intercept
    return future_years, future_k
