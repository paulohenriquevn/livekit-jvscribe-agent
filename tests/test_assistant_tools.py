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
        "weather_code": [2, 63, 0],
        "temperature_2m_max": [30.7, 28.2, 31.0],
        "temperature_2m_min": [20.8, 19.9, 20.1],
        "precipitation_probability_max": [69, 90, 10],
    },
}


def test_time_is_spoken_with_weekday_and_month_names():
    assert assistant_tools.describe_time(datetime(2026, 11, 30, 16, 5)) == (
        "Agora são 16:05 de segunda-feira, 30 de novembro de 2026."
    )


def test_weather_gives_the_conditions_now_and_three_days_of_forecast():
    assert assistant_tools.describe_weather(GOIANIA, FORECAST) == (
        "Goiânia (Goiás, Brasil), agora: 27 graus, sensação de 31, parcialmente nublado, "
        "umidade de 67% e vento de 6 km/h. "
        "Hoje: parcialmente nublado, máxima de 31, mínima de 21 e chance de chuva de 69%. "
        "Amanhã: chuva, máxima de 28, mínima de 20 e chance de chuva de 90%. "
        "Depois de amanhã: céu limpo, máxima de 31, mínima de 20 e chance de chuva de 10%."
    )


def test_weather_code_outside_the_table_is_still_described():
    forecast = {**FORECAST, "current": {**FORECAST["current"], "weather_code": 1234}}

    assert "tempo instável" in assistant_tools.describe_weather(GOIANIA, forecast)


def test_rate_is_given_in_reais_with_a_decimal_comma_and_a_spoken_date():
    assert assistant_tools.describe_rate("USD", 5.5593, "2026-11-30") == (
        "Um dólar vale 5,56 reais, na cotação de referência de 30 de novembro."
    )


def test_search_results_are_numbered_and_their_snippets_cut():
    results = [
        {"title": "Título", "body": "x" * 500},
        {"title": "Outro", "body": "curto"},
    ]

    text = assistant_tools.describe_results(results)

    assert text.startswith("1. Título: " + "x" * 220 + " 2. Outro: curto")


def test_an_empty_search_says_so():
    assert assistant_tools.describe_results([]) == "A busca não trouxe resultados."


HOMONYMS = [
    {"name": "Bom Sucesso", "admin1": "Minas Gerais", "country": "Brasil"},
    {"name": "Bom Sucesso", "admin1": "Paraná", "country": "Brasil"},
    {"name": "Bom Sucesso", "admin1": "Paraíba", "country": "Brasil"},
]


def test_the_state_said_after_the_city_picks_among_cities_with_the_same_name():
    assert assistant_tools.choose_place(HOMONYMS, "parana")["admin1"] == "Paraná"
    assert assistant_tools.choose_place(HOMONYMS, "Minas Gerais")["admin1"] == "Minas Gerais"


def test_without_a_state_or_with_an_unknown_one_the_first_city_is_used():
    assert assistant_tools.choose_place(HOMONYMS, "")["admin1"] == "Minas Gerais"
    assert assistant_tools.choose_place(HOMONYMS, "minhas gerais")["admin1"] == "Minas Gerais"


async def test_a_city_said_with_its_state_and_no_comma_is_found(monkeypatch):
    asked = []

    async def fake_geocoding(url, params):
        asked.append(params["name"])
        return {"results": HOMONYMS} if params["name"] == "Bom Sucesso" else {}

    monkeypatch.setattr(assistant_tools, "_get_json", fake_geocoding)

    place = await assistant_tools.find_place("Bom Sucesso Paraná")

    assert place["admin1"] == "Paraná"
    assert asked == ["Bom Sucesso Paraná", "Bom Sucesso"]


def test_a_query_about_news_is_recognized_with_or_without_the_accent():
    assert assistant_tools.asks_for_news("últimas notícias do Brasil")
    assert assistant_tools.asks_for_news("NOTICIAS de tecnologia")
    assert not assistant_tools.asks_for_news("presidente da França")


def test_news_results_name_their_source():
    results = [
        {"title": "Manchete", "source": "Jornal", "body": "resumo"},
        {"title": "Outra", "body": "texto"},
    ]

    assert assistant_tools.describe_news(results) == (
        "Notícia 1 (Jornal): Manchete. resumo\nNotícia 2 (fonte não informada): Outra. texto"
    )


def test_wikipedia_snippets_lose_their_highlight_markup():
    pages = [
        {
            "title": "Canberra",
            "snippet": 'a <span class="searchmatch">capital</span> da Austrália',
        }
    ]

    assert assistant_tools.describe_wikipedia(pages) == "1. Canberra: a capital da Austrália"


async def names_asked_for(monkeypatch, spoken: str) -> tuple[list[str], dict]:
    asked = []
    cities = {
        "Bom Sucesso": HOMONYMS,
        "São Paulo": [{"name": "São Paulo", "admin1": "São Paulo", "country": "Brasil"}],
    }

    async def fake_geocoding(url, params):
        asked.append(params["name"])
        return {"results": cities[params["name"]]} if params["name"] in cities else {}

    monkeypatch.setattr(assistant_tools, "_get_json", fake_geocoding)
    return asked, await assistant_tools.find_place(spoken)


async def test_a_state_abbreviation_after_the_city_picks_the_state(monkeypatch):
    _, place = await names_asked_for(monkeypatch, "Bom Sucesso PR")

    assert place["admin1"] == "Paraná"


async def test_the_country_said_at_the_end_is_ignored(monkeypatch):
    _, place = await names_asked_for(monkeypatch, "Bom Sucesso MG Brasil")

    assert place["admin1"] == "Minas Gerais"


async def test_a_state_abbreviation_alone_means_the_state_capital(monkeypatch):
    _, place = await names_asked_for(monkeypatch, "SP")

    assert (place["name"], place["admin1"]) == ("São Paulo", "São Paulo")


def test_news_drops_results_whose_snippet_is_a_cookie_notice():
    results = [
        {"title": "Tecnologia", "source": "Portal", "body": "Cookies técnicos: são usados para..."},
        {"title": "Robô vence torneio", "source": "Portal", "body": "A equipe ganhou em São Paulo."},
    ]

    assert assistant_tools.describe_news(results) == (
        "Notícia 1 (Portal): Robô vence torneio. A equipe ganhou em São Paulo."
    )
