"""Tool: check_weather.

Weather lookup sits behind a small Protocol so a real weather API can be
plugged in later without changing check_weather's signature. No such API is
configured yet, so MockWeatherProvider (deterministic demo data) is used by
default.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from app.tools.errors import ToolExecutionError, ToolInputError

_CONDITIONS = ["Sunny", "Partly Cloudy", "Cloudy", "Light Rain", "Clear Skies"]


@dataclass(frozen=True)
class WeatherForecast:
    location: str
    date: date
    condition: str
    temperature_celsius: float
    precipitation_chance_percent: float
    source: str


class WeatherProvider(Protocol):
    def get_forecast(self, location: str, forecast_date: date) -> WeatherForecast: ...


class MockWeatherProvider:
    """Demo weather provider producing a deterministic, illustrative forecast
    per (location, date). Not real weather data — swap in a real weather API
    for production use.
    """

    def get_forecast(self, location: str, forecast_date: date) -> WeatherForecast:
        key = f"{location.strip().lower()}|{forecast_date.isoformat()}"
        seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)

        return WeatherForecast(
            location=location,
            date=forecast_date,
            condition=_CONDITIONS[seed % len(_CONDITIONS)],
            temperature_celsius=round(20.0 + (seed % 150) / 10.0, 1),  # illustrative: ~20-35 C
            precipitation_chance_percent=float(seed % 101),  # illustrative: 0-100%
            source="mock_demo_data",
        )


def check_weather(
    location: str,
    forecast_date: date,
    provider: WeatherProvider | None = None,
) -> WeatherForecast:
    """Fetch a weather forecast for a wedding location and date."""
    if not location.strip():
        raise ToolInputError("location must not be empty")

    active_provider = provider or MockWeatherProvider()

    try:
        return active_provider.get_forecast(location, forecast_date)
    except Exception as exc:
        raise ToolExecutionError(
            f"Failed to fetch weather forecast for '{location}' on {forecast_date}: {exc}"
        ) from exc
