"""
Збір даних: поєднує завантаження з API (data_sources) та запис у БД (database).

  - collect_data_once() -- один цикл збору "живих" поточних курсів;
  - backfill_history()  -- одноразове наповнення БД історією за N днів.
"""

import time

from config import CRYPTO_ASSETS, CURRENCY_ASSETS, HISTORY_DAYS, HTTP_PAUSE_SEC
from data_sources import (
    fetch_crypto_history,
    fetch_crypto_prices,
    fetch_currency_history,
    fetch_currency_rate,
)
from database import save_many, save_rate, save_rate_with_timestamp


def collect_data_once():
    """Один цикл збору поточних даних: крипта + валюти -> зберегти в БД."""
    # Одним запитом -- усі криптовалюти (економія ліміту CoinGecko)
    try:
        prices = fetch_crypto_prices(list(CRYPTO_ASSETS.keys()))
        for api_id, short_ticker in CRYPTO_ASSETS.items():
            if api_id in prices:
                item = prices[api_id]
                save_rate("crypto", short_ticker, item["price"],
                          item["market_cap"], item["volume"])
                print(f"[OK] {short_ticker}: {item['price']}")
    except Exception as e:
        print(f"[ПОМИЛКА] crypto: {e}")

    for ticker in CURRENCY_ASSETS:
        try:
            timestamp, rate = fetch_currency_rate(ticker)
            # під датою дії курсу (exchangedate): повторний збір не дублює запис
            save_rate_with_timestamp("currency", ticker, rate, timestamp)
            print(f"[OK] {ticker}: {rate} (курс на {timestamp[:10]})")
        except Exception as e:
            print(f"[ПОМИЛКА] {ticker}: {e}")


def backfill_history(days: int = HISTORY_DAYS):
    """
    Одноразово наповнює БД історичними даними за `days` днів для всіх
    активів -- достатньо спостережень для графіків і порівняння методів
    без тижнів очікування накопичення "живих" даних.
    Повторний запуск безпечний: дублікати ігноруються на рівні БД.
    """
    print(f"=== Довантаження історії за {days} днів ===")

    for api_id, short_ticker in CRYPTO_ASSETS.items():
        try:
            time.sleep(HTTP_PAUSE_SEC)   # безкоштовний CoinGecko обмежує частоту запитів
            history = fetch_crypto_history(api_id, days)
            save_many("crypto", short_ticker, history)
            print(f"[OK] {short_ticker}: завантажено {len(history)} точок історії")
        except Exception as e:
            print(f"[ПОМИЛКА] історія {short_ticker}: {e}")

    for ticker in CURRENCY_ASSETS:
        try:
            history = fetch_currency_history(ticker)
            save_many("currency", ticker, history)
            print(f"[OK] {ticker}: завантажено {len(history)} точок історії")
        except Exception as e:
            print(f"[ПОМИЛКА] історія {ticker}: {e}")
