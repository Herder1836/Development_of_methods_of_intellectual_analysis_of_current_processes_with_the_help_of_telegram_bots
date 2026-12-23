"""
Експорт таблиць у CSV (UTF-8 з BOM, щоб Excel одразу правильно читав кирилицю).

Два формати: стандартний (роздільник «,», десяткова крапка) і «для Excel»
(роздільник «;», десяткова кома) -- його очікує Excel з українською чи
російською локаллю.

Види експорту: history, forecast, metrics, validation, correlation, portfolio.
"""

import csv
import io

import correlation
import portfolio
import validation
from analysis import analyze
from config import ALL_TICKERS
from i18n import method_name, tr

KINDS = ("history", "forecast", "metrics", "validation", "correlation", "portfolio")


def _cell(value, excel: bool):
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        text = f"{value:.10g}"
        return text.replace(".", ",") if excel else text
    return value


def _to_bytes(header: list, rows: list, excel: bool) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, delimiter=";" if excel else ",", lineterminator="\r\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow([_cell(v, excel) for v in row])
    return buffer.getvalue().encode("utf-8-sig")


def _analysis(ticker: str) -> dict:
    if ticker not in ALL_TICKERS:
        raise ValueError(f"Невідомий тікер {ticker}")
    a = analyze(ticker)
    if a is None:
        raise ValueError(f"Немає даних для активу {ticker}")
    return a


def export_csv(kind: str, ticker: str = None, field: str = "price", mode: str = "levels",
               holdings: list = None, lang: str = "uk", excel: bool = False):
    """Повертає (ім'я файлу, байти CSV)."""
    _ = tr(lang)
    if kind == "history":
        a = _analysis(ticker)
        h = a["history"]
        trend = dict(zip(a["trend"]["dates"], a["trend"]["values"])) if a.get("trend") else {}
        rows = [(d, p, s, trend.get(d)) for d, p, s in zip(h["dates"], h["prices"], h["sma7"] or [None] * len(h["dates"]))]
        header = [_("дата", "date"), _("ціна", "price"), "SMA7", _("тренд ФНЧ", "LPF trend")]
        return f"{ticker}_history.csv", _to_bytes(header, rows, excel)

    if kind == "forecast":
        a = _analysis(ticker)
        f = a["forecast"]
        if not f:
            raise ValueError("Недостатньо даних для прогнозу")
        band = f.get("band") or {}
        others = f.get("others", {})
        names = list(others)
        header = ([_("дата", "date"), _("прогноз", "forecast"), _("метод", "method"),
                   _("нижня межа 80%", "lower 80%"), _("верхня межа 80%", "upper 80%")]
                  + [method_name(n, lang) for n in names])
        rows = []
        for i, d in enumerate(f["dates"]):
            rows.append([d, f["values"][i], method_name(f["method"], lang),
                         (band.get("lower") or [None] * 99)[i], (band.get("upper") or [None] * 99)[i]]
                        + [others[n][i] for n in names])
        return f"{ticker}_forecast.csv", _to_bytes(header, rows, excel)

    if kind == "metrics":
        a = _analysis(ticker)
        header = [_("метод", "method"), "MAE", "RMSE", "MAPE %", _("напрямок %", "direction %"),
                  _("до наївного", "vs naive"), _("прогнозів", "forecasts")]
        rows = [(method_name(m["method"], lang), m["MAE"], m["RMSE"], m["MAPE_%"], m["accuracy_%"],
                 m["vs_naive"], m["n_forecasts"]) for m in a["metrics"]]
        return f"{ticker}_metrics.csv", _to_bytes(header, rows, excel)

    if kind == "validation":
        if ticker not in ALL_TICKERS:
            raise ValueError(f"Невідомий тікер {ticker}")
        v = validation.validate(ticker)
        header = [_("метод", "method"), _("горизонт, днів", "horizon, days"), "MAPE %", _("до наївного", "vs naive"),
                  "DM stat", "DM p", _("DM p (Бонферроні)", "DM p (Bonferroni)"), _("висновок", "verdict"),
                  _("покриття 80%: постійна σ", "80% coverage: constant σ"), _("покриття 80%: EWMA", "80% coverage: EWMA"),
                  _("покриття 80%: GARCH", "80% coverage: GARCH"),
                  _("блоків краще за наївний", "blocks better than naive"), _("блоків усього", "blocks total")]
        verdicts = {"better": _("краще", "better"), "worse": _("гірше", "worse"), "ns": _("не значуще", "n.s."), None: ""}
        rows = []
        for m in v["methods"]:
            for h in v["horizons"]:
                x = m["by_horizon"][str(h)]
                rows.append([method_name(m["method"], lang), h, x["mape"], x["vs_naive"], x["dm_stat"], x["dm_p"],
                             x["dm_p_adj"], verdicts[x["verdict"]],
                             x["intervals"]["constant"]["coverage_%"], x["intervals"]["ewma"]["coverage_%"],
                             x["intervals"]["garch"]["coverage_%"], m["blocks"]["beats_naive"], v["blocks"]["n"]])
        return f"{ticker}_validation.csv", _to_bytes(header, rows, excel)

    if kind == "correlation":
        c = correlation.correlation_matrix(field, mode)
        rows = [[t] + row for t, row in zip(c["tickers"], c["matrix"])]
        return f"correlation_{field}_{mode}.csv", _to_bytes([""] + c["tickers"], rows, excel)

    if kind == "portfolio":
        v = portfolio.valuation(holdings or [])
        header = [_("актив", "asset"), _("кількість", "amount"), _("ціна", "price"), _("валюта ціни", "quote currency"),
                  _("вартість, USD", "value, USD"), _("частка, %", "share, %"),
                  _("зміна за добу, %", "1-day change, %"), _("зміна за 7 днів, %", "7-day change, %"),
                  _("ціна купівлі", "cost"), _("P&L, %", "P&L, %"), _("P&L (у валюті ціни)", "P&L (quote currency)")]
        rows = [(p["ticker"], p["amount"], p["price"], p["quote"], p["value_usd"], p["share_%"], p["change_1d_%"],
                 p["change_7d_%"], p["cost"], p["pnl_%"], p["pnl_abs"]) for p in v["positions"]]
        rows.append([])
        rows.append([_("РАЗОМ, USD", "TOTAL, USD"), "", "", "", v["total_usd"]])
        rows.append([_("РАЗОМ, грн", "TOTAL, UAH"), "", "", "", v["total_uah"]])
        return "portfolio.csv", _to_bytes(header, rows, excel)

    raise ValueError(f"Невідомий тип експорту: {kind}")
