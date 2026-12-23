"""
Отримання даних із зовнішніх API:
  - CoinGecko  -- криптовалюти (поточна ціна та історія);
  - НБУ        -- офіційний курс валют (поточний та історія).

Модуль лише завантажує й повертає дані. Зберігання в БД -- у collector.py.
Усі запити йдуть через _get(): кілька спроб з наростаючою паузою (при 429
враховується заголовок Retry-After). Усі часові мітки -- у UTC.
"""

import time
from datetime import datetime, timedelta, timezone

import requests

from config import HISTORY_DAYS, HTTP_BACKOFF_SEC, HTTP_HEADERS, HTTP_RETRIES


def _get(url: str, params=None, timeout: int = 15) -> requests.Response:
    """GET із повторами при мережевих збоях, 429 і 5xx."""
    last_error = None
    for attempt in range(HTTP_RETRIES):
        pause = HTTP_BACKOFF_SEC * (2 ** attempt)
        try:
            response = requests.get(url, params=params, headers=HTTP_HEADERS, timeout=timeout)
        except requests.RequestException as e:
            last_error = e
        else:
            if response.status_code == 429 or response.status_code >= 500:
                last_error = RuntimeError(f"HTTP {response.status_code} від {url.split('?')[0]}")
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    pause = max(pause, int(retry_after))
            else:
                return response
        if attempt < HTTP_RETRIES - 1:
            print(f"[ПОВТОР] {last_error}; наступна спроба через {pause} с")
            time.sleep(pause)
    raise RuntimeError(f"Не вдалося отримати дані після {HTTP_RETRIES} спроб: {last_error}")


def _utc_iso(timestamp_ms: float) -> str:
    dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
    return dt.replace(tzinfo=None).isoformat(timespec="seconds")


# ---------------------------------------------------------------------
# CoinGecko (крипта)
# ---------------------------------------------------------------------

def fetch_crypto_prices(tickers: list) -> dict:
    """
    Отримує поточні дані декількох криптовалют ОДНИМ запитом до CoinGecko
    (економніше для rate limit, ніж окремий запит на кожен тікер).
    tickers: наприклад ['bitcoin', 'ethereum'].
    Повертає {ticker: {"price", "market_cap", "volume"}} (ціна в USD;
    market_cap і volume можуть бути None, якщо CoinGecko їх не віддав).
    """
    url = "https://api.coingecko.com/api/v3/simple/price"
    params = {"ids": ",".join(tickers), "vs_currencies": "usd",
              "include_market_cap": "true", "include_24hr_vol": "true"}
    response = _get(url, params=params, timeout=10)

    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(
            f"CoinGecko повернув не-JSON відповідь (код {response.status_code}): "
            f"{response.text[:200]}"
        )

    result = {}
    for ticker in tickers:
        if ticker in data and "usd" in data[ticker]:
            item = data[ticker]
            result[ticker] = {"price": item["usd"],
                              "market_cap": item.get("usd_market_cap"),
                              "volume": item.get("usd_24h_vol")}
        else:
            print(f"[ПОМИЛКА] {ticker}: відсутній у відповіді CoinGecko")
    return result


def fetch_crypto_history(ticker: str = "bitcoin", days: int = HISTORY_DAYS) -> list:
    """
    Завантажує історію криптовалюти за останні `days` днів одним запитом
    (endpoint market_chart): ціна, ринкова капіталізація, обсяг торгів.
    Повертає список (timestamp_iso_utc, price, market_cap, volume).

    CoinGecko віддає щогодинні точки до 90 днів і щодобові (о 00:00 UTC) --
    для більших періодів. Щодобова точка о 00:00 -- це значення НА КІНЕЦЬ
    попередньої доби, тому її мітка зсувається на секунду назад, і денний ряд
    ("останнє значення доби") лишається узгодженим з щогодинними даними.
    """
    url = f"https://api.coingecko.com/api/v3/coins/{ticker}/market_chart"
    params = {"vs_currency": "usd", "days": days}
    response = _get(url, params=params, timeout=20)

    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(f"CoinGecko: не-JSON відповідь при завантаженні історії {ticker}")
    if "prices" not in data:
        raise RuntimeError(
            f"CoinGecko: несподівана відповідь при завантаженні історії: {str(data)[:200]}"
        )

    caps = {int(ts): v for ts, v in data.get("market_caps", [])}
    vols = {int(ts): v for ts, v in data.get("total_volumes", [])}
    daily_mode = days > 90
    result = []
    for timestamp_ms, price in data["prices"]:
        ts = int(timestamp_ms)
        shifted = ts - 1000 if daily_mode and ts % 86_400_000 == 0 else ts
        result.append((_utc_iso(shifted), price, caps.get(ts), vols.get(ts)))
    return result


# ---------------------------------------------------------------------
# НБУ (валюти)
# ---------------------------------------------------------------------

def _nbu_date_to_iso(exchangedate: str) -> str:
    """'12.11.2026' -> '2026-11-12T00:00:00' (дата дії курсу, а не час запиту)."""
    day, month, year = exchangedate.split(".")
    return f"{year}-{month}-{day}T00:00:00"


def fetch_currency_rate(ticker: str = "USD") -> tuple:
    """
    Отримує поточний офіційний курс валюти через API НБУ (без ключа).
    Повертає (timestamp_iso, rate), де timestamp -- ДАТА ДІЇ курсу з поля
    exchangedate. НБУ публікує курс заздалегідь (на наступний робочий день),
    тому зберігати його під поточним часом було б хибно.
    """
    url = "https://bank.gov.ua/NBUStatService/v1/statdirectory/exchangenew"
    response = _get(url, params={"json": "", "valcode": ticker}, timeout=10)

    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(
            f"НБУ API повернув не-JSON відповідь (код {response.status_code}): "
            f"{response.text[:200]}"
        )

    if not data:
        raise ValueError(f"НБУ API не повернув даних для валюти {ticker}")

    record = data[0]
    return _nbu_date_to_iso(record["exchangedate"]), record["rate"]


def fetch_currency_history(ticker: str = "USD", start_date: str = None,
                           end_date: str = None) -> list:
    """
    Завантажує історію офіційного курсу валюти НБУ за діапазон дат.
    Дати у форматі YYYYMMDD; якщо не вказані -- останні HISTORY_DAYS днів.
    Повертає список кортежів (timestamp_iso, price).

    Для діапазону дат потрібен ендпоінт exchange_site (exchangenew повертає
    лише одне значення). Параметр json передається БЕЗ "=", тому URL
    збирається вручну -- інакше НБУ ігнорує діапазон дат.
    """
    now = datetime.now(timezone.utc)
    if end_date is None:
        end_date = now.strftime("%Y%m%d")
    if start_date is None:
        start_date = (now - timedelta(days=HISTORY_DAYS)).strftime("%Y%m%d")

    url = (
        "https://bank.gov.ua/NBU_Exchange/exchange_site"
        f"?start={start_date}&end={end_date}"
        f"&valcode={ticker.lower()}&sort=exchangedate&order=asc&json"
    )
    response = _get(url, timeout=15)

    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(f"НБУ API: не-JSON відповідь при завантаженні історії {ticker}")

    if not isinstance(data, list):
        raise RuntimeError(
            f"НБУ API (історія {ticker}): несподівана структура відповіді: {str(data)[:200]}"
        )

    return [(_nbu_date_to_iso(record["exchangedate"]), record["rate"]) for record in data]
