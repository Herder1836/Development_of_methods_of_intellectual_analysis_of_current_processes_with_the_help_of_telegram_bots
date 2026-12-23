"""
Графіки для бота: повертають PNG у вигляді байтів (без збереження на диск).
Використовується об'єктний API matplotlib (Figure), а не pyplot -- він
безпечний для виклику з кількох потоків. Підписи двомовні (параметр lang).
"""

import io
from datetime import date

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib.figure import Figure

from i18n import asset_name, method_name, tr

BLUE, ORANGE, AQUA, PURPLE, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8b5cf6", "#6b6a66"
DAYS_SHOWN = 60


def _to_png(fig: Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=150)
    return buffer.getvalue()


def _dates(strings):
    return [date.fromisoformat(s) for s in strings]


def _style(ax):
    ax.grid(True, alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))


def forecast_png(a: dict, lang: str = "uk") -> bytes:
    """Курс за останні дні, тренд ФНЧ, прогноз і 80 % інтервал (дані з analysis.analyze)."""
    _ = tr(lang)
    history = a["history"]
    n = min(DAYS_SHOWN, len(history["prices"]))
    x = _dates(history["dates"][-n:])
    prices = np.array(history["prices"][-n:])

    fig = Figure(figsize=(8, 4.4))
    ax = fig.subplots()
    ax.plot(x, prices, color=BLUE, linewidth=2, label=_("Курс", "Price"))
    if a.get("trend"):
        ax.plot(_dates(a["trend"]["dates"]), a["trend"]["values"], color=PURPLE, linewidth=1.6,
                label=_("Тренд ФНЧ", "LPF trend"))
    f = a.get("forecast")
    if f:
        fx = [x[-1]] + _dates(f["dates"])
        ax.plot(fx, [prices[-1]] + f["values"], "--", color=ORANGE, linewidth=2,
                label=_("Прогноз", "Forecast") + f" ({method_name(f['method'], lang)})")
        band = f.get("band")
        if band:
            ax.fill_between(fx, [prices[-1]] + band["lower"], [prices[-1]] + band["upper"], color=ORANGE,
                            alpha=0.15, label=_("Інтервал", "Interval") + f" {band['level']} %")
    currency = a["currency_label"] if lang == "uk" else ("USD" if a["kind"] == "crypto" else "UAH")
    ax.set_title(f"{asset_name(a['ticker'], a['name'], lang)} ({a['ticker']}), {currency}")
    _style(ax)
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    return _to_png(fig)


def corr_png(result: dict, lang: str = "uk") -> bytes:
    """Теплова карта кореляцій (результат correlation.correlation_matrix)."""
    _ = tr(lang)
    tickers, matrix = result["tickers"], np.array(result["matrix"])
    fig = Figure(figsize=(6, 5.2))
    ax = fig.subplots()
    image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(tickers)))
    ax.set_xticklabels(tickers, fontsize=9)
    ax.set_yticks(range(len(tickers)))
    ax.set_yticklabels(tickers, fontsize=9)
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=9)
    kind = _("прирости", "returns") if result["mode"] == "returns" else _("значення", "levels")
    ax.set_title(_("Кореляція", "Correlation") + f" ({kind}), {result['n']} " + _("днів", "days"))
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    return _to_png(fig)


def compare_png(c: dict, lang: str = "uk") -> bytes:
    """Два активи на одному графіку, обидва нормовано до 100 на початку періоду."""
    _ = tr(lang)
    x = _dates(c["dates"])
    fig = Figure(figsize=(8, 4.4))
    ax = fig.subplots()
    ax.plot(x, c["a_norm"], color=BLUE, linewidth=2, label=f"{c['a']} ({c['a_change_%']:+.1f}%)")
    ax.plot(x, c["b_norm"], color=ORANGE, linewidth=2, label=f"{c['b']} ({c['b_change_%']:+.1f}%)")
    ax.axhline(100, color=GRAY, linewidth=1, linestyle=":")
    ax.set_title(f"{c['a']} vs {c['b']}: " + _("динаміка (старт = 100)", "performance (start = 100)"))
    _style(ax)
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    return _to_png(fig)


def portfolio_png(v: dict, lang: str = "uk") -> bytes:
    """Вартість портфеля в USD (ретроспективно, за поточними кількостями) та склад за вартістю."""
    _ = tr(lang)
    fig = Figure(figsize=(9, 4.4))
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.2, 1]})
    ax1.plot(_dates(v["history"]["dates"]), v["history"]["usd"], color=BLUE, linewidth=2)
    ax1.set_title(_("Вартість портфеля, USD", "Portfolio value, USD"))
    _style(ax1)
    labels = [p["ticker"] for p in v["positions"]]
    sizes = [p["value_usd"] for p in v["positions"]]
    ax2.pie(sizes, labels=labels, autopct="%1.0f%%", startangle=90, textprops={"fontsize": 8})
    ax2.set_title(_("Склад", "Allocation"))
    fig.tight_layout()
    return _to_png(fig)
