"""
Оцінка якості методів прогнозу -- ядро методики.

Перевірка методом ковзного вікна (walk-forward): для кожного з останніх
N днів метод бачить лише попередню історію (останні `depth` днів), прогнозує
наступний день, і цей прогноз порівнюється з фактом. Так оцінка спирається
на N прогнозів, а не на один короткий відрізок, тому результат стійкіший.

Метрики: MAE, RMSE, MAPE (у %, порівнянна між активами різного масштабу),
точність напрямку руху курсу та відношення MAPE методу до MAPE наївного
прогнозу «завтра як сьогодні» (vs_naive < 1 -- метод кращий за еталон).

Окремо досліджується (висновки 5-6 розд. 6 посібника):
  - залежність точності від ГЛИБИНИ попередньої історії;
  - залежність методу структурної ідентифікації від ЧАСТОТИ ЗРІЗУ ФНЧ.
"""

import numpy as np

from config import DEPTHS, FORECAST_DAYS, MIN_TRAIN_DAYS, N_ORIGINS, RESEARCH_ORIGINS, TRAIN_DEPTH
from database import get_daily_series
from forecasting import (BASELINE_METHOD, METHODS, forecast_cached,
                         structural_forecast_fixed_cutoff)


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Середня абсолютна похибка (Mean Absolute Error)."""
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Корінь із середньоквадратичної похибки (Root Mean Squared Error)."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Середня абсолютна похибка у відсотках (Mean Absolute Percentage Error)."""
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def direction_accuracy(y_true: np.ndarray, y_pred: np.ndarray, last_known: np.ndarray):
    """
    Частка правильно вгаданого напрямку руху курсу (зростання/падіння)
    відносно останнього відомого значення, у відсотках.

    Якщо метод узагалі не прогнозує зміни (наївний прогноз збігається з
    останнім значенням), напрямок не визначений -- повертається None, а не
    оманливі 0 %.
    """
    true_direction = np.sign(y_true - last_known)
    pred_direction = np.sign(y_pred - last_known)
    if not np.any(pred_direction):
        return None
    return float(np.mean(true_direction == pred_direction) * 100)


def _round_or_none(value, digits: int):
    return None if value is None else round(value, digits)


def _window(prices: np.ndarray, end: int, depth) -> np.ndarray:
    """Останні `depth` значень до моменту `end` (не включно)."""
    return prices[max(0, end - depth):end] if depth else prices[:end]


def _load(ticker: str) -> np.ndarray:
    return np.array(get_daily_series(ticker)[1], dtype=float)


def _origins(prices: np.ndarray, n_origins: int) -> int:
    """Скільки точок прогнозу реально можна взяти (мінімум MIN_TRAIN_DAYS історії)."""
    return min(n_origins, len(prices) - MIN_TRAIN_DAYS)


def _one_step_predictions(prices: np.ndarray, first: int, depth: int) -> dict:
    """
    Прогнози на крок уперед усіх методів у точках first..len-1: {метод: масив}.
    Береться перший крок із кешованого прогнозу на FORECAST_DAYS кроків, тож ті
    самі обчислення використовують і оцінка, і валідація.
    """
    per_origin = [forecast_cached(_window(prices, i, depth), FORECAST_DAYS)
                  for i in range(first, len(prices))]
    return {name: np.array([f[name][0] for f in per_origin]) for name in METHODS}


def evaluate_methods_on_ticker(ticker: str, n_origins: int = N_ORIGINS,
                               depth: int = TRAIN_DEPTH) -> list:
    """
    Walk-forward оцінка всіх методів з METHODS для одного активу; метод у
    кожній точці бачить лише останні `depth` днів історії.
    Повертає список словників (по одному на метод); порожній список --
    якщо даних замало.
    """
    prices = _load(ticker)
    n_origins = _origins(prices, n_origins)
    if n_origins < 3:
        print(f"Недостатньо даних для {ticker}: потрібно щонайменше "
              f"{MIN_TRAIN_DAYS + 3} днів, є {len(prices)}")
        return []

    first = len(prices) - n_origins
    actual = prices[first:]
    last_known = prices[first - 1:-1]
    predictions = _one_step_predictions(prices, first, depth)

    results = []
    for method_name in METHODS:
        predicted = predictions[method_name]
        results.append({
            "ticker": ticker,
            "method": method_name,
            "MAE": round(mae(actual, predicted), 4),
            "RMSE": round(rmse(actual, predicted), 4),
            "MAPE_%": round(mape(actual, predicted), 3),
            "accuracy_%": _round_or_none(direction_accuracy(actual, predicted, last_known), 1),
            "n_forecasts": int(n_origins),
        })

    # Відношення до еталона (наївного прогнозу): чи справді метод щось дає
    baseline = next((r["MAPE_%"] for r in results if r["method"] == BASELINE_METHOD), None)
    for r in results:
        r["vs_naive"] = round(r["MAPE_%"] / baseline, 3) if baseline else None
    return results


def one_step_errors(ticker: str, method_name: str, n_origins: int = N_ORIGINS,
                    depth: int = TRAIN_DEPTH) -> np.ndarray:
    """
    Відносні похибки (прогноз - факт) / факт методу на крок уперед у тих самих
    точках walk-forward перевірки. За ними будується інтервал прогнозу.
    """
    prices = _load(ticker)
    n_origins = _origins(prices, n_origins)
    if n_origins < 3:
        return np.array([])
    first = len(prices) - n_origins
    predicted = _one_step_predictions(prices, first, depth)[method_name]
    actual = prices[first:]
    return (predicted - actual) / actual


def evaluate_depth_sensitivity(ticker: str, depths=DEPTHS, n_origins: int = RESEARCH_ORIGINS) -> dict:
    """
    Залежність MAPE кожного методу від глибини історії. Точки прогнозу в
    усіх варіантах ті самі, тому глибини порівнюються чесно; беруться лише
    ті глибини, для яких історії вистачає на повне вікно.
    Повертає {"depths": [...], "n_forecasts": N, "series": {метод: [MAPE...]}}.
    """
    prices = _load(ticker)
    n_origins = _origins(prices, n_origins)
    first = len(prices) - n_origins
    usable = [d for d in depths if d <= first and d >= MIN_TRAIN_DAYS]
    if n_origins < 3 or not usable:
        return {"depths": [], "n_forecasts": 0, "series": {}}

    actual = prices[first:]
    series = {name: [] for name in METHODS}
    for depth in usable:
        predictions = _one_step_predictions(prices, first, depth)
        for name in METHODS:
            series[name].append(round(mape(actual, predictions[name]), 3))
    return {"depths": usable, "n_forecasts": int(n_origins), "series": series}


def evaluate_cutoff_sensitivity(ticker: str, depth: int = TRAIN_DEPTH,
                                n_origins: int = RESEARCH_ORIGINS) -> dict:
    """
    Залежність MAPE методу структурної ідентифікації від частоти зрізу ФНЧ
    (кількості збережених гармонік ДПФ). Для порівняння повертаються MAPE
    варіанта з автоматичним добором частоти й наївного прогнозу.
    """
    prices = _load(ticker)
    n_origins = _origins(prices, n_origins)
    if n_origins < 3:
        return {"cutoffs": [], "mape": [], "auto_mape": None, "naive_mape": None}

    first = len(prices) - n_origins
    actual = prices[first:]
    window_len = min(depth, first)
    cutoffs = list(range(2, window_len // 2 + 2))
    curve = []
    for k_cut in cutoffs:
        predicted = np.array([structural_forecast_fixed_cutoff(_window(prices, i, depth), 1, k_cut)[0]
                              for i in range(first, len(prices))])
        curve.append(round(mape(actual, predicted), 3))

    by_name = {r["method"]: r["MAPE_%"] for r in evaluate_methods_on_ticker(ticker, n_origins, depth)}
    return {"cutoffs": cutoffs, "mape": curve, "depth": depth, "n_forecasts": int(n_origins),
            "auto_mape": by_name.get("Структурна ідентифікація з ФНЧ"),
            "naive_mape": by_name.get(BASELINE_METHOD)}


def best_method(results: list) -> str:
    """Назва методу з найменшою відсотковою похибкою (MAPE)."""
    return min(results, key=lambda r: r["MAPE_%"])["method"] if results else ""


def beats_naive(results: list) -> bool:
    """True, якщо найкращий за MAPE метод точніший за наївний еталон."""
    return bool(results) and best_method(results) != BASELINE_METHOD


def _fmt_opt(value) -> str:
    return "—" if value is None else str(value)


def print_comparison_table(results: list):
    """Друкує результати порівняння методів у вигляді простої таблиці."""
    print(f"{'Тікер':<7}{'Метод':<35}{'MAE':<11}{'RMSE':<11}{'MAPE, %':<10}"
          f"{'Напрямок, %':<13}{'vs наївний':<10}")
    for r in results:
        print(f"{r['ticker']:<7}{r['method']:<35}{r['MAE']:<11}{r['RMSE']:<11}"
              f"{r['MAPE_%']:<10}{_fmt_opt(r['accuracy_%']):<13}{_fmt_opt(r['vs_naive']):<10}")
