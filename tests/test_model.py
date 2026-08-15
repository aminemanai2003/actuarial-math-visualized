import numpy as np
import pytest

from actuarial_math_visualized.model import (
    fit_lee_carter,
    forecast_period_index,
    illustrative_surface,
)


def test_fit_satisfies_identification_constraints() -> None:
    ages, years, log_rates = illustrative_surface()
    fit = fit_lee_carter(ages, years, log_rates)

    assert fit.fitted_log_rates.shape == log_rates.shape
    assert fit.b_x.sum() == pytest.approx(1.0, abs=1e-10)
    assert fit.k_t.mean() == pytest.approx(0.0, abs=1e-10)
    assert np.isfinite(fit.fitted_log_rates).all()


def test_recent_period_index_forecast_continues_improvement() -> None:
    ages, years, log_rates = illustrative_surface()
    fit = fit_lee_carter(ages, years, log_rates)
    future_years, future_k = forecast_period_index(years, fit.k_t, horizon=20)

    assert future_years[0] == 2021
    assert future_years[-1] == 2040
    assert future_k[-1] < future_k[0]


def test_projected_age_65_mortality_is_positive_and_lower() -> None:
    ages, years, log_rates = illustrative_surface()
    fit = fit_lee_carter(ages, years, log_rates)
    _, future_k = forecast_period_index(years, fit.k_t, horizon=20)
    age_65_index = int(np.where(ages == 65)[0][0])

    current = fit.mortality_curve(float(fit.k_t[-1]))[age_65_index]
    projected = fit.mortality_curve(float(future_k[-1]))[age_65_index]

    assert current > 0
    assert projected > 0
    assert projected < current


def test_rejects_mismatched_surface_shape() -> None:
    ages, years, log_rates = illustrative_surface()

    with pytest.raises(ValueError, match="shape"):
        fit_lee_carter(ages, years, log_rates[:-1])
