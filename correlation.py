"""
Кореляційний аналіз (розд. 5 і 6.5 посібника).

  - correlation_matrix -- матриця коефіцієнтів кореляції (Пірсона) між активами
    для обраної характеристики (ціна, капіталізація, обсяг);
  - autocorrelation    -- автокореляційна функція ряду: за нею оцінюється
    «період кореляції», а отже, і розумний горизонт прогнозу.

Режими: 'levels' -- за самими значеннями (як у табл. 6.4 посібника) і
'returns' -- за логарифмічними приростами. На рівнях корелює майже все, що
має тренд («хибна кореляція»), тому для висновків надійніший режим 'returns'.
"""

import numpy as np

from config import ALL_TICKERS, ASSET_NAMES
from database import FIELDS, get_daily_series


def _tickers_for(field: str, tickers=None) -> list:
    """Капіталізація й обсяг є лише в криптовалют; ціна -- у всіх активів."""
    pool = tickers or ALL_TICKERS
    if field == "price":
        return list(pool)
    return [t for t in pool if ASSET_NAMES.get(t, (t, "crypto"))[1] == "crypto"]


def aligned_series(tickers: list, field: str = "price", days: int = None):
    """
    Денні ряди, обрізані до спільних дат (перетин): тільки за такими даними
    коефіцієнти між активами можна порівнювати. Повертає (dates, matrix),
    де matrix має форму (дні, активи).
    """
    series = {}
    for ticker in tickers:
        dates, values = get_daily_series(ticker, field=field)
        if values:
            series[ticker] = dict(zip(dates, values))
    if len(series) < 2:
        raise ValueError("Недостатньо активів з даними для кореляції")
    common = sorted(set.intersection(*(set(s) for s in series.values())))
    if days:
        common = common[-days:]
    if len(common) < 10:
        raise ValueError("Спільних днів замало для розрахунку кореляції")
    used = [t for t in tickers if t in series]
    matrix = np.array([[series[t][d] for t in used] for d in common], dtype=float)
    return used, common, matrix


def _to_returns(matrix: np.ndarray) -> np.ndarray:
    if np.any(matrix <= 0):
        raise ValueError("Є нульові або від'ємні значення -- прирости не визначені")
    return np.diff(np.log(matrix), axis=0)


def correlation_matrix(field: str = "price", mode: str = "levels",
                       days: int = None, tickers=None) -> dict:
    """Матриця кореляцій між активами для характеристики field."""
    if field not in FIELDS:
        raise ValueError(f"Невідома характеристика: {field}")
    if mode not in ("levels", "returns"):
        raise ValueError(f"Невідомий режим: {mode}")
    used, common, matrix = aligned_series(_tickers_for(field, tickers), field, days)
    data = _to_returns(matrix) if mode == "returns" else matrix
    # актив із нульовою дисперсією (ідеально плоский ряд) дає NaN -- замінюємо на 0
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    return {
        "field": field, "mode": mode, "tickers": used,
        "n": int(len(data)), "from": common[0], "to": common[-1],
        "matrix": [[round(float(v), 3) for v in row] for row in corr],
    }


def autocorrelation(ticker: str, field: str = "price", mode: str = "returns",
                    max_lag: int = 30) -> dict:
    """
    Автокореляційна функція ряду для лагів 0..max_lag.
    Повертає також межу значущості ±1,96/√n (для приростів) і
    decay_lag -- перший лаг, де ACF падає нижче 1/e (характерний «період
    кореляції» для режиму levels).
    """
    if field not in FIELDS:
        raise ValueError(f"Невідома характеристика: {field}")
    dates, values = get_daily_series(ticker, field=field)
    if len(values) < max_lag + 10:
        raise ValueError("Замало даних для автокореляційної функції")
    x = np.array(values, dtype=float)
    if mode == "returns":
        x = _to_returns(x.reshape(-1, 1)).ravel()
    elif mode != "levels":
        raise ValueError(f"Невідомий режим: {mode}")
    x = x - x.mean()
    denominator = float(np.sum(x * x))
    if denominator == 0:
        raise ValueError("Ряд сталий -- автокореляція не визначена")
    acf = [float(np.sum(x[:len(x) - k] * x[k:]) / denominator) for k in range(max_lag + 1)]
    decay = next((k for k, v in enumerate(acf) if v < 1 / np.e), None)
    return {
        "ticker": ticker, "field": field, "mode": mode, "n": int(len(x)),
        "lags": list(range(max_lag + 1)), "acf": [round(v, 3) for v in acf],
        "conf": round(1.96 / np.sqrt(len(x)), 3), "decay_lag": decay,
    }
