from datetime import date

import pytest

from app.tools.errors import ToolExecutionError, ToolInputError
from app.tools.weather import WeatherForecast, check_weather


class _FakeProvider:
    def get_forecast(self, location: str, forecast_date: date) -> WeatherForecast:
        return WeatherForecast(
            location=location,
            date=forecast_date,
            condition="Sunny",
            temperature_celsius=28.0,
            precipitation_chance_percent=5.0,
            source="fake_provider",
        )


class _FailingProvider:
    def get_forecast(self, location: str, forecast_date: date) -> WeatherForecast:
        raise RuntimeError("provider unavailable")


def test_check_weather_returns_deterministic_mock_forecast() -> None:
    forecast_date = date(2026, 12, 5)

    first = check_weather("Chennai", forecast_date)
    second = check_weather("Chennai", forecast_date)

    assert first == second
    assert first.source == "mock_demo_data"
    assert 0.0 <= first.precipitation_chance_percent <= 100.0


def test_check_weather_varies_by_location_and_date() -> None:
    forecast_a = check_weather("Chennai", date(2026, 12, 5))
    forecast_b = check_weather("Madurai", date(2026, 12, 5))

    assert (forecast_a.condition, forecast_a.temperature_celsius) != (
        forecast_b.condition,
        forecast_b.temperature_celsius,
    )


def test_check_weather_uses_injected_provider() -> None:
    forecast = check_weather("Chennai", date(2026, 12, 5), provider=_FakeProvider())

    assert forecast.source == "fake_provider"
    assert forecast.condition == "Sunny"


def test_check_weather_wraps_provider_failures() -> None:
    with pytest.raises(ToolExecutionError):
        check_weather("Chennai", date(2026, 12, 5), provider=_FailingProvider())


def test_check_weather_rejects_blank_location() -> None:
    with pytest.raises(ToolInputError):
        check_weather("  ", date(2026, 12, 5))
