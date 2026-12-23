import threading
import time
from datetime import date, timedelta

import numpy as np

import volatility
from config import (ANALYSIS_CACHE_SEC, ASSET_NAMES, FORECAST_DAYS, INTERVAL_SIGMA,
                    MIN_TRAIN_DAYS, TRAIN_DEPTH, VOL_DEPTH)
from database import get_daily_series
from evaluation import beats_naive, best_method, evaluate_methods_on_ticker, one_step_errors
from forecasting import BASELINE_METHOD, fit_structural_lpf, forecast_cached
from i18n import rsi_state
from indicators import calc_rsi, calc_sma

SMA_WINDOW = 7
DISCLAIMER = "Навчальна розробка, а не фінансова порада."


def _pct_change(prices: np.ndarray, days: int):
    """Зміна ціни за останні `days` днів, у відсотках (None, якщо даних замало)."""
    if len(prices) <= days:
        return None
    return round(float((prices[-1] / prices[-1 - days] - 1) * 100), 2)


def _rsi_label(value: float) -> str:
    if value >= 70:
        return "перекупленість"
    if value <= 30:
        return "перепроданість"
    return "нейтральна зона"


_cache = {}                 # ticker -> (час обчислення, результат)
_cache_lock = threading.Lock()


def analyze(ticker: str, use_cache: bool = True):
    """
    Аналіз активу з коротким кешем: оцінка методів (walk-forward) коштує
    сотні мілісекунд, а дані оновлюються раз на COLLECT_INTERVAL_MIN хвилин,
    тож перераховувати її на кожен запит немає сенсу.
    """
    now = time.monotonic()
    if use_cache:
        with _cache_lock:
            hit = _cache.get(ticker)
        if hit and now - hit[0] < ANALYSIS_CACHE_SEC:
            return hit[1]
    result = _analyze(ticker)
    if result is not None:
        with _cache_lock:
            _cache[ticker] = (now, result)
    return result


def _interval(ticker: str, method: str, values, prices: np.ndarray) -> dict:
    """
    Орієнтовний 80 % інтервал прогнозу. Масштаб задають похибки методу на крок
    уперед (walk-forward перевірка), а динаміку з горизонтом -- оцінка
    волатильності за доходностями (constant / ewma / garch, див. volatility.py
    і config.INTERVAL_SIGMA). Це наближення: воно припускає нормальний
    розподіл; фактичне покриття перевіряє validation.py.
    """
    errors = one_step_errors(ticker, method)
    if len(errors) < 5:
        return None
    returns = volatility.log_returns(prices[-(VOL_DEPTH + 1):])
    half = volatility.half_widths(returns, errors, len(values), INTERVAL_SIGMA)
    values = np.asarray(values, dtype=float)
    return {"level": 80, "sigma_kind": INTERVAL_SIGMA,
            "sigma_%": round(float(half[0] / volatility.Z80 * 100), 3),
            "lower": [round(float(v), 4) for v in values * (1 - half)],
            "upper": [round(float(v), 4) for v in values * (1 + half)]}


def _trend_and_model(dates: list, prices: np.ndarray):
    """
    Низькочастотний тренд (ФНЧ) за вікном TRAIN_DEPTH і параметри моделі,
    обраної алгоритмом 6.2: кількість збережених гармонік і ступінь полінома.
    """
    window = prices[-TRAIN_DEPTH:]
    if len(window) < MIN_TRAIN_DAYS:
        return None, None
    fit = fit_structural_lpf(window)
    trend = {"dates": dates[-len(window):],
             "values": [round(float(v), 4) for v in fit["filtered"]]}
    model = {"k_cut": int(fit["k_cut"]), "degree": int(fit["degree"]),
             "window": int(len(window)), "harmonics_total": int(len(window) // 2 + 1)}
    return trend, model


def _analyze(ticker: str):
    """Повертає словник з аналізом активу або None, якщо даних немає."""
    dates, prices_list = get_daily_series(ticker)
    if len(prices_list) < 2:
        return None
    prices = np.array(prices_list, dtype=float)

    name, kind = ASSET_NAMES.get(ticker, (ticker, "crypto"))
    rsi = round(float(calc_rsi(prices)), 1)

    # SMA(7), вирівняна по довжині ряду (перші точки -- None)
    sma_values = []
    if len(prices) >= SMA_WINDOW:
        sma = calc_sma(prices, SMA_WINDOW)
        sma_values = [None] * (SMA_WINDOW - 1) + [round(float(v), 4) for v in sma]

    metrics = evaluate_methods_on_ticker(ticker)
    best = best_method(metrics)

    forecast, trend, model = None, None, None
    if best and len(prices) >= MIN_TRAIN_DAYS:
        window = prices[-TRAIN_DEPTH:]
        all_forecasts = forecast_cached(window, FORECAST_DAYS)
        values = all_forecasts[best]
        last_day = date.fromisoformat(dates[-1])
        forecast = {
            "method": best,
            "dates": [(last_day + timedelta(days=i + 1)).isoformat() for i in range(FORECAST_DAYS)],
            "values": [round(float(v), 4) for v in values],
            "band": _interval(ticker, best, values, prices),
            # прогнози решти методів -- щоб порівняти траєкторії, а не лише «переможця»
            "others": {name: [round(float(v), 4) for v in vals]
                       for name, vals in all_forecasts.items() if name != best},
        }
        trend, model = _trend_and_model(dates, prices)

    return {
        "ticker": ticker,
        "name": name,
        "kind": kind,
        "currency_label": "USD" if kind == "crypto" else "грн",
        "last_price": round(float(prices[-1]), 4),
        "last_date": dates[-1],
        "change_1d_pct": _pct_change(prices, 1),
        "change_7d_pct": _pct_change(prices, 7),
        "rsi": rsi,
        "rsi_label": _rsi_label(rsi),
        "rsi_state": rsi_state(rsi),
        "history": {"dates": dates, "prices": [round(float(p), 4) for p in prices], "sma7": sma_values},
        "trend": trend,
        "model": model,
        "metrics": metrics,
        "best_method": best,
        "baseline_method": BASELINE_METHOD,
        "beats_naive": beats_naive(metrics),
        "train_depth": TRAIN_DEPTH,
        "forecast": forecast,
        "disclaimer": DISCLAIMER,
    }
