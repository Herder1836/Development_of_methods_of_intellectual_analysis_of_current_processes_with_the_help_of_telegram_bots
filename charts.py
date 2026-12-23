from datetime import date

import matplotlib

matplotlib.use("Agg")  # зберігати у файл, не відкриваючи вікно
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import correlation
import evaluation
import spectral
import validation
from config import CHARTS_DIR, CRYPTO_ASSETS, TEST_STEPS
from database import get_daily_series
from forecasting import METHODS, forecast_all

CHARTS_DIR.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6b6a66"
PURPLE, PINK, GOLD = "#8b5cf6", "#d6336c", "#b58900"

# Кольори методів (фіксований порядок -> той самий колір скрізь).
# Кольорів має бути не менше, ніж методів у forecasting.METHODS.
_PALETTE = [BLUE, ORANGE, AQUA, PURPLE, PINK, GOLD, "#0e9aa7", "#8d6e63", "#546e7a", "#7cb342"]
assert len(_PALETTE) >= len(METHODS), "додайте кольори для нових методів"
METHOD_COLORS = dict(zip(METHODS, _PALETTE))


def _style(ax):
    """Спільне оформлення осей: легка сітка, без зайвих рамок, дати знизу."""
    ax.grid(True, alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))


def _to_dates(date_strings):
    return [date.fromisoformat(d) for d in date_strings]


def _unit(ticker: str) -> str:
    return "Ціна, USD" if ticker in CRYPTO_ASSETS.values() else "Курс, грн"


def _save(name: str):
    path = CHARTS_DIR / name
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[OK] Графік збережено: {path}")


def plot_price_history(ticker: str):
    """Динаміка курсу за денним рядом з датами на осі X."""
    dates, prices = get_daily_series(ticker)
    if not prices:
        print(f"Немає даних для побудови графіка {ticker}")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(_to_dates(dates), prices, color=BLUE, linewidth=2)
    ax.set_title(f"Динаміка курсу {ticker} (денні значення)")
    ax.set_xlabel("Дата")
    ax.set_ylabel(_unit(ticker))
    _style(ax)
    fig.tight_layout()
    _save(f"history_{ticker}.png")


def plot_forecast_comparison(ticker: str, test_steps: int = TEST_STEPS):
    """
    Реальні дані проти прогнозу кожного методу на відкладених `test_steps`
    днях: наочно видно, який метод точніше відтворює реальну поведінку.
    """
    dates, prices_list = get_daily_series(ticker)
    if len(prices_list) < test_steps + 20:
        print(f"Недостатньо даних для графіка прогнозу {ticker}")
        return

    prices = np.array(prices_list, dtype=float)
    d = _to_dates(dates)
    train, real = prices[:-test_steps], prices[-test_steps:]
    x_train, x_test = d[:-test_steps], d[-test_steps:]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x_train[-30:], train[-30:], color=GRAY, linewidth=1.8, label="Історичні дані")
    ax.plot(x_test, real, color="#111", linewidth=2.2, marker="o", label="Реальні значення")
    for name, forecast in forecast_all(train, test_steps).items():
        ax.plot(x_test, forecast, "--", color=METHOD_COLORS[name],
                linewidth=1.8, marker="x", label=name)
    ax.set_title(f"Порівняння методів прогнозу для {ticker} (відкладені {test_steps} днів)")
    ax.set_xlabel("Дата")
    ax.set_ylabel(_unit(ticker))
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    _save(f"forecast_{ticker}.png")


def plot_methods_metrics_bar(results: list, ticker: str):
    """Стовпчики MAE та RMSE методів для одного активу."""
    if not results:
        return
    methods = [r["method"] for r in results]
    x = np.arange(len(methods))
    w = 0.36

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - w / 2, [r["MAE"] for r in results], w, label="MAE", color=BLUE)
    ax.bar(x + w / 2, [r["RMSE"] for r in results], w, label="RMSE", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Похибка")
    ax.set_title(f"Похибки методів для {ticker} (walk-forward, {results[0]['n_forecasts']} прогнозів)")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25, axis="y")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save(f"metrics_{ticker}.png")


def plot_mape_all_assets(all_results: dict):
    """Стовпчики MAPE усіх методів для всіх активів (одна діаграма)."""
    tickers = [t for t, r in all_results.items() if r]
    if not tickers:
        return
    methods = list(METHODS)
    x = np.arange(len(tickers))
    w = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for i, m in enumerate(methods):
        vals = [next(r["MAPE_%"] for r in all_results[t] if r["method"] == m) for t in tickers]
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, vals, w, label=m, color=METHOD_COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(tickers)
    ax.set_ylabel("MAPE, %")
    ax.set_title("Похибка прогнозу на добу вперед: криптовалюти й валюти")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25, axis="y")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save("mape_all_assets.png")


# ---------------------------------------------------------------------
# Дослідницькі графіки (розд. 5-6 посібника та висновки 5-6 розд. 6)
# ---------------------------------------------------------------------

def plot_correlation_heatmap(field: str = "price", mode: str = "levels"):
    """Матриця кореляцій між активами (аналог табл. 6.4 посібника)."""
    result = correlation.correlation_matrix(field, mode)
    tickers, matrix = result["tickers"], np.array(result["matrix"])
    labels = {"price": "ціна", "market_cap": "капіталізація", "volume": "обсяг"}
    kind = "прирости" if mode == "returns" else "значення"

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(tickers)))
    ax.set_xticklabels(tickers, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(tickers)))
    ax.set_yticklabels(tickers, fontsize=8)
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title(f"Кореляція: {labels[field]} ({kind}), {result['n']} днів")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    _save(f"corr_{field}_{mode}.png")


def plot_spectrum(ticker: str, field: str = "price"):
    """Амплітудний спектр ряду залежно від періоду (пошук прихованих періодичностей)."""
    result = spectral.spectrum(ticker, field)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(result["periods"], result["amplitude_rel"], color=BLUE, linewidth=1.8)
    ax.axvline(7, color=ORANGE, linestyle="--", linewidth=1.2, label="7 днів")
    ax.set_xscale("log")
    ax.set_xlabel("Період, днів")
    ax.set_ylabel("Амплітуда, % від максимальної")
    ax.set_title(f"Спектр {ticker} ({field}), {result['n']} днів")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save(f"spectrum_{ticker}_{field}.png")


def plot_acf(ticker: str, mode: str = "returns"):
    """Автокореляційна функція з межами значущості."""
    result = correlation.autocorrelation(ticker, mode=mode)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(result["lags"], result["acf"], color=BLUE)
    if mode == "returns":
        ax.axhline(result["conf"], color=ORANGE, linestyle="--", linewidth=1)
        ax.axhline(-result["conf"], color=ORANGE, linestyle="--", linewidth=1)
    ax.set_xlabel("Лаг, днів")
    ax.set_ylabel("Автокореляція")
    ax.set_title(f"Автокореляційна функція {ticker} ({'прирости' if mode == 'returns' else 'значення'})")
    ax.grid(True, alpha=0.25, axis="y")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save(f"acf_{ticker}_{mode}.png")


def plot_depth_sensitivity(ticker: str):
    """MAPE методів залежно від глибини попередньої історії."""
    result = evaluation.evaluate_depth_sensitivity(ticker)
    if not result["depths"]:
        print(f"Недостатньо даних для аналізу глибини історії {ticker}")
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, values in result["series"].items():
        ax.plot(result["depths"], values, marker="o", linewidth=1.8,
                color=METHOD_COLORS[name], label=name)
    ax.set_xlabel("Глибина історії, днів")
    ax.set_ylabel("MAPE, %")
    ax.set_title(f"Залежність похибки від глибини історії: {ticker} ({result['n_forecasts']} прогнозів)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save(f"depth_{ticker}.png")


def plot_cutoff_sensitivity(ticker: str):
    """MAPE структурної ідентифікації залежно від частоти зрізу ФНЧ."""
    result = evaluation.evaluate_cutoff_sensitivity(ticker)
    if not result["cutoffs"]:
        print(f"Недостатньо даних для аналізу частоти зрізу {ticker}")
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(result["cutoffs"], result["mape"], marker="o", color=BLUE, linewidth=1.8,
            label="Фіксована частота зрізу")
    if result["auto_mape"] is not None:
        ax.axhline(result["auto_mape"], color=ORANGE, linestyle="--", label="Автоматичний добір (алгоритм 6.2)")
    if result["naive_mape"] is not None:
        ax.axhline(result["naive_mape"], color=GRAY, linestyle=":", label="Наївний прогноз")
    ax.set_xlabel("Кількість збережених гармонік ДПФ")
    ax.set_ylabel("MAPE, %")
    ax.set_title(f"Чутливість до частоти зрізу ФНЧ: {ticker}")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(True, alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save(f"cutoff_{ticker}.png")


def plot_horizons(ticker: str):
    """MAPE методів і фактичне покриття 80 % інтервалу залежно від горизонту прогнозу."""
    result = validation.validate(ticker)
    hs = result["horizons"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for m in result["methods"]:
        color = METHOD_COLORS[m["method"]]
        ax1.plot(hs, [m["by_horizon"][str(h)]["mape"] for h in hs], marker="o", color=color,
                 linewidth=1.8, label=m["method"])
        kind = result["interval"]["default_kind"]
        cover = [m["by_horizon"][str(h)]["intervals"][kind]["coverage_%"] for h in hs]
        ax2.plot(hs, [np.nan if c is None else c for c in cover], marker="o", color=color, linewidth=1.8)
    ax1.set_title(f"Похибка залежно від горизонту: {ticker} ({result['n_targets']} днів)")
    ax1.set_ylabel("MAPE, %")
    ax1.legend(fontsize=8, frameon=False)
    ax2.axhline(result["nominal"], color="#111", linestyle="--", linewidth=1.2, label="Заявлені 80 %")
    ax2.set_title(f"Фактичне покриття інтервалу (σ: {result['interval']['default_kind']})")
    ax2.set_ylabel("Частка фактів у смузі, %")
    ax2.set_ylim(0, 100)
    ax2.legend(fontsize=8, frameon=False)
    for ax in (ax1, ax2):
        ax.set_xlabel("Горизонт, днів")
        ax.set_xticks(hs)
        ax.grid(True, alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    _save(f"horizons_{ticker}.png")
