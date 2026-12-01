"""What the voice agent can look up: the time, the weather, exchange rates and the web.

Each function returns one short text in Portuguese that the LLM reads to write its spoken
answer. None of the services needs an API key.
"""

from __future__ import annotations

import asyncio
import re
import socket
import unicodedata
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import aiohttp

USER_AGENT = "livekit-jvscribe-agent"
REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=8)
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
EXCHANGE_URL = "https://api.frankfurter.dev/v1/latest"
WIKIPEDIA_URL = "https://pt.wikipedia.org/w/api.php"
WEB_ENGINES = ("yahoo", "bing")
SEARCH_RESULTS = 4
NEWS_RESULTS = 5
# Shorter than a web snippet: five items are read by the LLM before it says the first word.
NEWS_SNIPPET_CHARACTERS = 120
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

CURRENCY_NAMES = {
    "USD": "dólar", "EUR": "euro", "GBP": "libra", "ARS": "peso argentino", "JPY": "iene",
    "BRL": "real", "CAD": "dólar canadense", "CHF": "franco suíço", "CNY": "yuan",
}  # fmt: skip


class PlaceNotFoundError(LookupError):
    """The geocoding service knows no place with that name."""


class UnknownCurrencyError(LookupError):
    """The exchange rate service has no rate for that currency code."""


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


def describe_rate(currency: str, rate: float, quoted_on: str) -> str:
    name = CURRENCY_NAMES.get(currency, currency)
    reais = f"{rate:.2f}".replace(".", ",")
    day = date.fromisoformat(quoted_on)
    return (
        f"Um {name} vale {reais} reais, na cotação de referência "
        f"de {day.day} de {MONTHS[day.month - 1]}."
    )


def describe_results(results: list[dict[str, str]]) -> str:
    if not results:
        return "A busca não trouxe resultados."
    return " ".join(
        f"{position}. {result['title']}: {result['body'][:SNIPPET_CHARACTERS]}"
        for position, result in enumerate(results, start=1)
    )


async def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    headers = {"User-Agent": USER_AGENT}
    # IPv4 only: on a host with an IPv6 address and no IPv6 route to the service, the connection
    # attempt uses up the whole timeout before IPv4 is tried.
    connector = aiohttp.TCPConnector(family=socket.AF_INET)
    async with aiohttp.ClientSession(
        timeout=REQUEST_TIMEOUT, headers=headers, connector=connector
    ) as session:
        async with session.get(url, params=params) as response:
            response.raise_for_status()
            return await response.json()


def _folded(text: str) -> str:
    """Lower case with no accents or punctuation, to compare place names as they are spoken."""
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", plain).split())


def choose_place(candidates: list[dict[str, Any]], region_hint: str) -> dict[str, Any]:
    """The candidate whose state or country matches the hint, else the first, most populous one."""
    hint = _folded(region_hint)
    if hint:
        for candidate in candidates:
            regions = (_folded(candidate.get(key) or "") for key in ("admin1", "country"))
            if any(region and (region in hint or hint in region) for region in regions):
                return candidate
    return candidates[0]


async def find_place(spoken: str) -> dict[str, Any]:
    """Resolves a place as people say it, such as "Bom Sucesso Minas Gerais".

    The geocoding service matches the city name alone, so a name followed by its state finds
    nothing. The words are tried as a city name from the longest prefix to the shortest, and
    the words left over pick among cities that share the name.
    """
    words = re.sub(r"[,;/-]", " ", spoken).split()
    while len(words) > 1 and _folded(words[-1]) in ("brasil", "brazil"):
        words.pop()
    if not words:
        raise PlaceNotFoundError(f"no place named {spoken!r}")
    state = STATES.get(words[-1].upper())
    if state and len(words) == 1:
        # A state alone means its capital, the usual sense of "tempo em SP".
        words = [*state[1].split(), *state[0].split()]
    elif state:
        words = [*words[:-1], *state[0].split()]
    for size in range(len(words), 0, -1):
        name, region_hint = " ".join(words[:size]), " ".join(words[size:])
        found = await _get_json(GEOCODING_URL, {"name": name, "count": 10, "language": "pt"})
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


def describe_news(results: list[dict[str, str]]) -> str:
    # Some news pages are indexed with their cookie notice as the snippet, which says nothing.
    results = [result for result in results if "cookie" not in (result.get("body") or "").lower()]
    if not results:
        return "A busca não trouxe resultados."
    return "\n".join(
        f"Notícia {position} ({result.get('source') or 'fonte não informada'}): "
        f"{result['title']}. {(result.get('body') or '')[:NEWS_SNIPPET_CHARACTERS]}"
        for position, result in enumerate(results, start=1)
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


async def search_web(query: str) -> str:
    """Titles and snippets of the first results for `query`, from news when it asks for news.

    Web results come from engines that answer an unofficial client: from a server they returned
    nothing for one query in four. So the engines are tried in order of how often they answered,
    and the Wikipedia API, which is official and needs no key, is the last resort.
    """
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    def search(kind: str) -> str:
        if kind == "news":
            return describe_news(DDGS().news(query, region="br-pt", max_results=NEWS_RESULTS))
        return describe_results(
            DDGS().text(query, region="br-pt", max_results=SEARCH_RESULTS, backend=kind)
        )

    kinds = ("news", *WEB_ENGINES) if asks_for_news(query) else WEB_ENGINES
    for kind in kinds:
        try:
            return await asyncio.to_thread(search, kind)
        except DDGSException:
            continue
    return await search_wikipedia(query)
