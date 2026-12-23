"""Порівняння двох активів: обидва ряди нормуються до 100 на початку періоду."""

import numpy as np

import correlation
from config import ALL_TICKERS


def compare(a: str, b: str, days: int = 90) -> dict:
    """
    Нормовані ряди двох активів (100 = значення на початку періоду), зміна за період,
    кореляція добових приростів і відносна сила (на скільки відсотків перший актив
    обігнав другий). Ряди обрізаються до спільних дат.
    """
    if a == b or a not in ALL_TICKERS or b not in ALL_TICKERS:
        raise ValueError("Оберіть два різні активи")
    used, dates, matrix = correlation.aligned_series([a, b], "price", None)
    if days:
        dates, matrix = dates[-(days + 1):], matrix[-(days + 1):]
    if len(dates) < 5:
        raise ValueError("Для порівняння замало спільних днів")
    x, y = matrix[:, 0], matrix[:, 1]
    xn, yn = 100 * x / x[0], 100 * y / y[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(np.diff(np.log(x)), np.diff(np.log(y)))[0, 1]
    return {
        "a": a, "b": b, "dates": dates, "n": len(dates),
        "a_norm": [round(float(v), 3) for v in xn], "b_norm": [round(float(v), 3) for v in yn],
        "a_change_%": round(float(xn[-1] - 100), 2), "b_change_%": round(float(yn[-1] - 100), 2),
        "outperformance_pp": round(float(xn[-1] - yn[-1]), 2),
        "corr_returns": None if np.isnan(corr) else round(float(corr), 3),
        "a_vol_%": round(float(np.std(np.diff(np.log(x))) * 100), 2),
        "b_vol_%": round(float(np.std(np.diff(np.log(y))) * 100), 2),
    }
