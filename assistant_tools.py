"""What the voice agent can look up: the time, the weather, exchange rates and the web.

Each function returns one short text in Portuguese that the LLM reads to write its spoken
answer. None of the services needs an API key.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import socket
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp

logger = logging.getLogger("jvscribe-agent.tools")

USER_AGENT = "livekit-jvscribe-agent"
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=8)
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
EXCHANGE_URL = "https://api.frankfurter.dev/v1/latest"
WIKIPEDIA_URL = "https://pt.wikipedia.org/w/api.php"
WEB_ENGINES = ("yahoo", "bing")
# Seconds one engine gets per request before the next one is tried.
SEARCH_ENGINE_TIMEOUT = 5
SEARCH_RESULTS = 4
# Five are fetched so that three are left after the unusable ones are dropped.
NEWS_RESULTS = 5
NEWS_SPOKEN = 3
# Shorter than a web snippet: every item is read by the LLM before it says the first word.
NEWS_SNIPPET_CHARACTERS = 120
# A news page indexed with its cookie notice as the snippet says nothing. Only these phrases
# count, in the part of the snippet that would be read: a story about cookies is still news.
COOKIE_NOTICE_PHRASES = (
    "cookies operacionais", "cookies tecnicos", "cookies essenciais", "cookies necessarios",
    "cookies sao usados", "usa cookies", "usamos cookies", "utiliza cookies",
    "utilizamos cookies", "politica de cookies", "aceitar cookies", "aceitar os cookies",
)  # fmt: skip
NEWS_KIND = "news"
WEB_KIND = "web"
FORECAST_DAYS = 3
DAY_NAMES = ("Hoje", "Amanhã", "Depois de amanhã")

# Brazilian state abbreviations as people say them after a city ("Bom Sucesso MG") or alone
# ("tempo em SP"), with the state name the geocoding service uses and the state capital.
STATES = {
    "AC": ("Acre", "Rio Branco"), "AL": ("Alagoas", "Maceió"), "AP": ("Amapá", "Macapá"),
    "AM": ("Amazonas", "Manaus"), "BA": ("Bahia", "Salvador"), "CE": ("Ceará", "Fortaleza"),
    "DF": ("Distrito Federal", "Brasília"), "ES": ("Espírito Santo", "Vitória"),
    "GO": ("Goiás", "Goiânia"), "MA": ("Maranhão", "São Luís"), "MT": ("Mato Grosso", "Cuiabá"),
    "MS": ("Mato Grosso do Sul", "Campo Grande"), "MG": ("Minas Gerais", "Belo Horizonte"),
    "PA": ("Pará", "Belém"), "PB": ("Paraíba", "João Pessoa"), "PR": ("Paraná", "Curitiba"),
    "PE": ("Pernambuco", "Recife"), "PI": ("Piauí", "Teresina"),
    "RJ": ("Rio de Janeiro", "Rio de Janeiro"), "RN": ("Rio Grande do Norte", "Natal"),
    "RS": ("Rio Grande do Sul", "Porto Alegre"), "RO": ("Rondônia", "Porto Velho"),
    "RR": ("Roraima", "Boa Vista"), "SC": ("Santa Catarina", "Florianópolis"),
    "SP": ("São Paulo", "São Paulo"), "SE": ("Sergipe", "Aracaju"), "TO": ("Tocantins", "Palmas"),
}  # fmt: skip
SNIPPET_CHARACTERS = 220
# Names people say that the geocoding service only knows by another spelling: asked for
# "Nova York" it returned one place, Nova Iorque in Maranhão.
SPOKEN_PLACE_NAMES = {"nova york": "Nova Iorque"}

WEEKDAYS = [
    "segunda-feira",
    "terça-feira",
    "quarta-feira",
    "quinta-feira",
    "sexta-feira",
    "sábado",
    "domingo",
]
MONTHS = [
    "janeiro", "fevereiro", "março", "abril", "maio", "junho",
    "julho", "agosto", "setembro", "outubro", "novembro", "dezembro",
]  # fmt: skip

# WMO weather interpretation codes, as returned by Open-Meteo.
WEATHER_CODES = {
    0: "céu limpo", 1: "poucas nuvens", 2: "parcialmente nublado", 3: "nublado",
    45: "neblina", 48: "neblina com geada",
    51: "garoa fraca", 53: "garoa", 55: "garoa forte",
    61: "chuva fraca", 63: "chuva", 65: "chuva forte",
    71: "neve fraca", 73: "neve", 75: "neve forte",
    80: "pancadas de chuva fracas", 81: "pancadas de chuva", 82: "pancadas de chuva fortes",
    95: "trovoadas", 96: "trovoadas com granizo", 99: "trovoadas com granizo forte",
}  # fmt: skip

# Only currencies the exchange rate service quotes: it answers 404 for the Argentine peso.
CURRENCY_NAMES = {
    "USD": "Um dólar", "EUR": "Um euro", "GBP": "Uma libra", "JPY": "Um iene",
    "BRL": "Um real", "CAD": "Um dólar canadense", "CHF": "Um franco suíço", "CNY": "Um yuan",
}  # fmt: skip


class PlaceNotFoundError(LookupError):
    """The geocoding service knows no place with that name."""


class UnknownCurrencyError(LookupError):
    """The exchange rate service has no rate for that currency code."""


class NoUsableResultsError(LookupError):
    """A search engine answered, and nothing it returned can be read out."""


@dataclass(frozen=True)
class SearchAnswer:
    """The text of a search and where it came from, `NEWS_KIND` or `WEB_KIND`."""

    text: str
    kind: str


def describe_time(now: datetime) -> str:
    return (
        f"Agora são {now:%H:%M} de {WEEKDAYS[now.weekday()]}, "
        f"{now.day} de {MONTHS[now.month - 1]} de {now.year}."
    )


def current_time(timezone: str) -> str:
    return describe_time(datetime.now(ZoneInfo(timezone)))


def describe_weather(place: dict[str, Any], forecast: dict[str, Any]) -> str:
    current, daily = forecast["current"], forecast["daily"]
    sky = WEATHER_CODES.get(current["weather_code"], "tempo instável")
    region = ", ".join(part for part in (place.get("admin1"), place.get("country")) if part)
    now = (
        f"{place['name']} ({region}), agora: {round(current['temperature_2m'])} graus, "
        f"sensação de {round(current['apparent_temperature'])}, {sky}, "
        f"umidade de {round(current['relative_humidity_2m'])}% e "
        f"vento de {round(current['wind_speed_10m'])} km/h."
    )
    days = [
        f"{DAY_NAMES[index]}: {WEATHER_CODES.get(daily['weather_code'][index], 'tempo instável')}, "
        f"máxima de {round(daily['temperature_2m_max'][index])}, "
        f"mínima de {round(daily['temperature_2m_min'][index])} e "
        f"chance de chuva de {round(daily['precipitation_probability_max'][index])}%."
        for index in range(min(len(DAY_NAMES), len(daily["temperature_2m_max"])))
    ]
    return " ".join([now, *days])


def spoken_reais(rate: float) -> str:
    """The rate with two decimals, or two significant digits when it is under ten centavos.

    Two decimals turn one yen, 0.0348 reais, into "0,03", 14% off, and one won into "0,00".
    """
    decimals = 2 if rate >= 0.1 or rate <= 0 else 1 - math.floor(math.log10(rate))
    return f"{rate:.{decimals}f}".replace(".", ",")


def describe_rate(currency: str, rate: float, quoted_on: str) -> str:
    one_unit = CURRENCY_NAMES.get(currency, f"Um {currency}")
    day = date.fromisoformat(quoted_on)
    return (
        f"{one_unit} vale {spoken_reais(rate)} reais, na cotação de referência "
        f"de {day.day} de {MONTHS[day.month - 1]}."
    )


def describe_results(results: list[dict[str, str]]) -> str:
    if not results:
        return "A busca não trouxe resultados."
    return " ".join(
        f"{position}. {result['title']}: {result['body'][:SNIPPET_CHARACTERS]}"
        for position, result in enumerate(results, start=1)
    )


def _new_session() -> aiohttp.ClientSession:
    # IPv4 only: on a host with an IPv6 address and no IPv6 route to the service, the connection
    # attempt uses up the whole timeout before IPv4 is tried.
    return aiohttp.ClientSession(
        timeout=REQUEST_TIMEOUT,
        headers={"User-Agent": USER_AGENT},
        connector=aiohttp.TCPConnector(family=socket.AF_INET),
    )


async def _get_json(
    url: str, params: dict[str, Any], session: aiohttp.ClientSession | None = None
) -> dict[str, Any]:
    """One GET. Pass `session` to reuse its connection across requests to the same host."""
    if session is None:
        async with _new_session() as own_session:
            return await _get_json(url, params, own_session)
    async with session.get(url, params=params) as response:
        response.raise_for_status()
        return await response.json()


def _folded(text: str) -> str:
    """Lower case with no accents or punctuation, to compare place names as they are spoken."""
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", plain).split())


def choose_place(
    candidates: list[dict[str, Any]], region_hint: str, *, must_match: bool = False
) -> dict[str, Any]:
    """The candidate whose state or country is the hint, else the first, most populous one.

    The hint has to name the region whole: matching a part of it sent "PA" (Pará) to Paraguay
    and "MT" to Mato Grosso do Sul. With `must_match`, no match raises `PlaceNotFoundError`
    instead of answering about a place in another region.
    """
    hint = _folded(region_hint)
    if hint:
        # The state decides before the country, and the whole hint before a part of it: the
        # hint may carry more than the region, as in "Paraná Brasil".
        for key in ("admin1", "country"):
            for candidate in candidates:
                if _folded(candidate.get(key) or "") == hint:
                    return candidate
        for key in ("admin1", "country"):
            for candidate in candidates:
                region = _folded(candidate.get(key) or "")
                if region and f" {region} " in f" {hint} ":
                    return candidate
        if must_match:
            raise PlaceNotFoundError(f"no place among the candidates is in {region_hint!r}")
    return candidates[0]


async def find_place(spoken: str) -> dict[str, Any]:
    """Resolves a place as people say it, such as "Bom Sucesso MG" or "Bom Sucesso Minas Gerais".

    The geocoding service matches the city name alone, so a name followed by its state finds
    nothing. A Brazilian state abbreviation at the end says where the city name stops: one
    request for the city, in Brazil, and the state picks among the homonyms. Without one, the
    words are tried as a city name from the longest prefix to the shortest, and the words left
    over pick among cities that share the name.
    """
    words = re.sub(r"[,;/-]", " ", spoken).split()
    while len(words) > 1 and _folded(words[-1]) in ("brasil", "brazil"):
        words.pop()
    if not words:
        raise PlaceNotFoundError(f"no place named {spoken!r}")
    state = STATES.get(words[-1].upper())
    if state:
        state_name, capital = state
        # A state alone means its capital, the usual sense of "tempo em SP".
        city = " ".join(words[:-1]) or capital
        found = await _get_json(
            GEOCODING_URL, {"name": city, "count": 20, "language": "pt", "countryCode": "BR"}
        )
        if not found.get("results"):
            raise PlaceNotFoundError(f"no place named {city!r} in Brazil")
        return choose_place(found["results"], state_name, must_match=True)
    words = SPOKEN_PLACE_NAMES.get(_folded(" ".join(words)), " ".join(words)).split()
    async with _new_session() as session:
        for size in range(len(words), 0, -1):
            name, region_hint = " ".join(words[:size]), " ".join(words[size:])
            found = await _get_json(
                GEOCODING_URL, {"name": name, "count": 10, "language": "pt"}, session
            )
            if found.get("results"):
                return choose_place(found["results"], region_hint)
    raise PlaceNotFoundError(f"no place named {spoken!r}")


async def weather(city: str) -> str:
    """Current conditions and three days of forecast for `city`, said with or without its state."""
    place = await find_place(city)
    forecast = await _get_json(
        FORECAST_URL,
        {
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m,relative_humidity_2m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": FORECAST_DAYS,
            "timezone": "auto",
        },
    )
    return describe_weather(place, forecast)


async def exchange_rate(currency: str) -> str:
    """Reference rate of one unit of `currency` in Brazilian reais."""
    code = currency.strip().upper()
    try:
        quote = await _get_json(EXCHANGE_URL, {"base": code, "symbols": "BRL"})
    except aiohttp.ClientResponseError as error:
        if error.status in (404, 422):
            raise UnknownCurrencyError(f"no exchange rate for currency {code!r}") from error
        raise
    return describe_rate(code, quote["rates"]["BRL"], quote["date"])


def asks_for_news(query: str) -> bool:
    return "noticia" in _folded(query)


def is_cookie_notice(result: dict[str, str]) -> bool:
    snippet = _folded((result.get("body") or "")[:NEWS_SNIPPET_CHARACTERS])
    return any(phrase in snippet for phrase in COOKIE_NOTICE_PHRASES)


def spoken_news(results: list[dict[str, str]]) -> list[dict[str, str]]:
    """The first `NEWS_SPOKEN` results worth reading out."""
    return [result for result in results if not is_cookie_notice(result)][:NEWS_SPOKEN]


def describe_news(results: list[dict[str, str]]) -> str:
    """The results of `spoken_news`, one per line. The count is cut here, not by the LLM."""
    items = spoken_news(results)
    if not items:
        return "A busca não trouxe resultados."
    return "\n".join(
        f"Notícia {position} ({result.get('source') or 'fonte não informada'}): "
        f"{result['title']}. {(result.get('body') or '')[:NEWS_SNIPPET_CHARACTERS]}"
        for position, result in enumerate(items, start=1)
    )


def describe_wikipedia(pages: list[dict[str, str]]) -> str:
    if not pages:
        return "A busca não trouxe resultados."
    return " ".join(
        f"{position}. {page['title']}: {re.sub(r'<[^>]+>', '', page['snippet'])[:SNIPPET_CHARACTERS]}"
        for position, page in enumerate(pages, start=1)
    )


async def search_wikipedia(query: str) -> str:
    found = await _get_json(
        WIKIPEDIA_URL,
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": SEARCH_RESULTS,
            "format": "json",
        },
    )
    return describe_wikipedia(found["query"]["search"])


async def search_web(query: str) -> SearchAnswer:
    """Titles and snippets of the first results for `query`, from news when it asks for news.

    Web results come from engines that answer an unofficial client: from a server they returned
    nothing for one query in four. So the engines are tried in order of how often they answered,
    and the Wikipedia API, which is official and needs no key, is the last resort. The answer
    says which kind of result it holds, because a query for news can end in web results.
    """
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    def search(kind: str) -> str:
        client = DDGS(timeout=SEARCH_ENGINE_TIMEOUT)
        if kind == NEWS_KIND:
            results = client.news(query, region="br-pt", max_results=NEWS_RESULTS)
            if not spoken_news(results):
                raise NoUsableResultsError(f"no readable news among {len(results)} results")
            return describe_news(results)
        return describe_results(
            client.text(query, region="br-pt", max_results=SEARCH_RESULTS, backend=kind)
        )

    kinds = (NEWS_KIND, *WEB_ENGINES) if asks_for_news(query) else WEB_ENGINES
    for kind in kinds:
        try:
            text = await asyncio.to_thread(search, kind)
        except (DDGSException, NoUsableResultsError) as error:
            logger.warning("search %r gave nothing for %r, trying the next: %s", kind, query, error)
            continue
        return SearchAnswer(text, NEWS_KIND if kind == NEWS_KIND else WEB_KIND)
    return SearchAnswer(await search_wikipedia(query), WEB_KIND)
