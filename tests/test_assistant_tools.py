"""The text each tool hands to the LLM."""

from __future__ import annotations

from datetime import datetime

import assistant_tools

GOIANIA = {"name": "Goiânia", "admin1": "Goiás", "country": "Brasil"}
FORECAST = {
    "current": {
        "temperature_2m": 27.4,
        "apparent_temperature": 30.6,
        "weather_code": 2,
        "wind_speed_10m": 6.4,
        "relative_humidity_2m": 67,
    },
    "daily": {
        "temperature_2m_max": [30.7],
        "temperature_2m_min": [20.8],
        "precipitation_probability_max": [69],
    },
}


def test_time_is_spoken_with_weekday_and_month_names():
    assert assistant_tools.describe_time(datetime(2026, 11, 30, 16, 5)) == (
        "Agora são 16:05 de segunda-feira, 30 de novembro de 2026."
    )


def test_weather_gives_rounded_conditions_and_the_range_of_the_day():
    assert assistant_tools.describe_weather(GOIANIA, FORECAST) == (
        "Goiânia (Goiás, Brasil): 27 graus, sensação de 31, parcialmente nublado, "
        "umidade de 67% e vento de 6 km/h. "
        "Hoje a máxima é 31, a mínima é 21 e a chance de chuva é 69%."
    )


def test_weather_code_outside_the_table_is_still_described():
    forecast = {**FORECAST, "current": {**FORECAST["current"], "weather_code": 1234}}

    assert "tempo instável" in assistant_tools.describe_weather(GOIANIA, forecast)


def test_rate_is_given_in_reais_with_a_decimal_comma_and_a_spoken_date():
    assert assistant_tools.describe_rate("USD", 5.5593, "2026-11-30") == (
        "Um dólar vale 5,56 reais, na cotação de referência de 30 de novembro."
    )


def test_search_results_are_numbered_and_their_snippets_cut():
    results = [{"title": "Título", "body": "x" * 500}, {"title": "Outro", "body": "curto"}]

    text = assistant_tools.describe_results(results)

    assert text.startswith("1. Título: " + "x" * 220 + " 2. Outro: curto")


def test_an_empty_search_says_so():
    assert assistant_tools.describe_results([]) == "A busca não trouxe resultados."
