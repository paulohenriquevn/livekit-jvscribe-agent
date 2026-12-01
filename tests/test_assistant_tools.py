"""The text each tool hands to the LLM."""

from __future__ import annotations

from datetime import datetime
from typing import ClassVar

import pytest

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

    async def fake_geocoding(url, params, session=None):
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


async def names_asked_for(monkeypatch, spoken: str) -> tuple[list[dict], dict]:
    asked = []
    cities = {
        "Bom Sucesso": HOMONYMS,
        "São Paulo": [{"name": "São Paulo", "admin1": "São Paulo", "country": "Brasil"}],
        "Nova Iorque": [{"name": "Nova Iorque", "admin1": "Nova Iorque", "country": "Estados Unidos"}],
    }

    async def fake_geocoding(url, params, session=None):
        asked.append(params)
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


def test_a_story_about_cookies_is_still_news():
    results = [
        {"title": "Google mantém cookies de terceiros", "source": "Portal", "body": "O Chrome..."},
        {"title": "Selic sobe", "source": "Portal", "body": "x" * 130 + " Este site usa cookies."},
    ]

    assert assistant_tools.describe_news(results) == (
        "Notícia 1 (Portal): Google mantém cookies de terceiros. O Chrome...\n"
        "Notícia 2 (Portal): Selic sobe. " + "x" * 120
    )


def test_news_are_cut_to_the_three_that_are_read_out():
    results = [{"title": f"Manchete {n}", "source": "Jornal", "body": "resumo"} for n in range(5)]

    assert assistant_tools.describe_news(results).count("\n") == 2


class FakeSearchClient:
    """Stands in for `ddgs.DDGS`: news that are all cookie notices, and one web result."""

    asked: ClassVar[list[str]] = []

    def __init__(self, timeout=None):
        pass

    def news(self, query, **options):
        self.asked.append("news")
        return [{"title": "Seção", "source": "Portal", "body": "Usamos cookies para..."}] * 5

    def text(self, query, backend, **options):
        self.asked.append(backend)
        return [{"title": "Resultado", "body": "texto"}]


async def test_news_that_are_all_cookie_notices_fall_back_to_the_next_engine(monkeypatch):
    import ddgs

    FakeSearchClient.asked = []
    monkeypatch.setattr(ddgs, "DDGS", FakeSearchClient)

    answer = await assistant_tools.search_web("notícias de tecnologia")

    assert FakeSearchClient.asked == ["news", "yahoo"]
    assert answer == assistant_tools.SearchAnswer("1. Resultado: texto", assistant_tools.WEB_KIND)


SAME_NAME_ABROAD = [
    {"name": "Conceição", "admin1": "Concepción", "country": "Paraguai"},
    {"name": "Conceição", "admin1": "Pará", "country": "Brasil"},
    {"name": "Conceição", "admin1": "Mato Grosso do Sul", "country": "Brasil"},
    {"name": "Conceição", "admin1": "Mato Grosso", "country": "Brasil"},
]


def test_a_state_name_does_not_match_a_longer_region_that_starts_with_it():
    assert assistant_tools.choose_place(SAME_NAME_ABROAD, "Pará")["country"] == "Brasil"
    assert assistant_tools.choose_place(SAME_NAME_ABROAD, "Mato Grosso")["admin1"] == "Mato Grosso"


def test_a_hint_with_more_than_the_region_still_picks_it():
    assert assistant_tools.choose_place(HOMONYMS, "Paraná Brasil")["admin1"] == "Paraná"


def test_a_required_state_with_no_city_in_it_is_not_found():
    with pytest.raises(assistant_tools.PlaceNotFoundError):
        assistant_tools.choose_place(HOMONYMS, "Acre", must_match=True)


async def test_a_state_abbreviation_costs_one_request_limited_to_brazil(monkeypatch):
    asked, place = await names_asked_for(monkeypatch, "Bom Sucesso MG")

    assert place["admin1"] == "Minas Gerais"
    assert [(params["name"], params.get("countryCode")) for params in asked] == [("Bom Sucesso", "BR")]


async def test_a_city_known_by_another_spelling_is_asked_for_by_that_spelling(monkeypatch):
    asked, place = await names_asked_for(monkeypatch, "Nova York")

    assert place["country"] == "Estados Unidos"
    assert [params["name"] for params in asked] == ["Nova Iorque"]


def test_a_rate_under_ten_centavos_keeps_two_significant_digits():
    assert assistant_tools.describe_rate("JPY", 0.034824, "2026-11-30").startswith(
        "Um iene vale 0,035 reais"
    )


def test_a_currency_is_named_with_its_article_and_an_unknown_one_by_its_code():
    assert assistant_tools.describe_rate("GBP", 7.1, "2026-11-30").startswith("Uma libra vale 7,10")
    assert assistant_tools.describe_rate("SEK", 0.52, "2026-11-30").startswith("Um SEK vale 0,52")
