"""
Портфель: оцінка вартості позицій і її динаміки.

Позиція -- це кількість активу (BTC, ETH... у штуках; USD, EUR -- у одиницях
валюти) та, необов'язково, середня ціна купівлі. Вартість рахується в USD:
  - криптовалюта: кількість * ціна в USD;
  - USD: сама сума; EUR: сума * (курс EUR / курс USD) за НБУ.
У гривнях вартість отримується множенням на курс USD НБУ.

Динаміка вартості РЕТРОСПЕКТИВНА: поточні кількості оцінюються за
історичними цінами («як змінилась би вартість цього набору»). Вона не
враховує, коли й за якою ціною позиції купувались.
"""

import numpy as np

from config import ALL_TICKERS, ASSET_NAMES
from database import get_daily_series

HISTORY_SHOWN = 90      # днів історії вартості у відповіді
CHANGE_WINDOWS = (1, 7, 30)


def _pct(series: np.ndarray, days: int):
    if len(series) <= days or series[-1 - days] == 0:
        return None
    return round(float((series[-1] / series[-1 - days] - 1) * 100), 2)


def valuation(holdings: list, days: int = HISTORY_SHOWN) -> dict:
    """holdings: [(ticker, amount, cost|None)] -> оцінка портфеля (словник, готовий до JSON)."""
    holdings = [(t, float(a), c) for t, a, c in holdings if t in ALL_TICKERS and a > 0]
    if not holdings:
        raise ValueError("Портфель порожній")

    series = {}
    for ticker in {t for t, _, _ in holdings} | {"USD"}:
        dates, values = get_daily_series(ticker)
        if not values:
            if ticker == "USD":
                raise ValueError("Для оцінки портфеля потрібен курс USD (дані ще не завантажені)")
            raise ValueError(f"Немає даних для активу {ticker}")
        series[ticker] = dict(zip(dates, values))

    common = sorted(set.intersection(*(set(s) for s in series.values())))[-(days + 1):]
    if len(common) < 2:
        raise ValueError("Недостатньо спільних днів для оцінки портфеля")
    usd_uah = np.array([series["USD"][d] for d in common])

    def value_usd(ticker, amount):
        if ticker == "USD":
            return np.full(len(common), amount)
        price = np.array([series[ticker][d] for d in common])
        return amount * price / usd_uah if ticker == "EUR" else amount * price

    values = {t: value_usd(t, a) for t, a, _ in holdings}
    total = sum(values.values())
    positions = []
    for ticker, amount, cost in holdings:
        name, kind = ASSET_NAMES[ticker]
        price = float(series[ticker][common[-1]])
        item = {"ticker": ticker, "name": name, "kind": kind,
                "quote": "USD" if kind == "crypto" else "UAH",
                "amount": amount, "price": round(price, 4),
                "value_usd": round(float(values[ticker][-1]), 2),
                "share_%": round(float(values[ticker][-1] / total[-1] * 100), 1),
                "change_1d_%": _pct(values[ticker], 1), "change_7d_%": _pct(values[ticker], 7),
                "cost": cost, "pnl_%": None, "pnl_abs": None}
        if cost:
            item["pnl_%"] = round((price / cost - 1) * 100, 2)
            item["pnl_abs"] = round((price - cost) * amount, 2)      # у валюті котирування (USD або UAH)
        positions.append(item)
    positions.sort(key=lambda p: -p["value_usd"])

    return {
        "base": "USD", "last_date": common[-1], "usd_uah": round(float(usd_uah[-1]), 4),
        "total_usd": round(float(total[-1]), 2), "total_uah": round(float(total[-1] * usd_uah[-1]), 2),
        "change_%": {str(w): _pct(total, w) for w in CHANGE_WINDOWS},
        "positions": positions,
        "history": {"dates": common, "usd": [round(float(v), 2) for v in total],
                    "uah": [round(float(v), 2) for v in total * usd_uah]},
        "retrospective": True,
    }
