"""
Тексти й картинки для бота та сповіщень (двомовні: uk / en). Тут немає
залежності від Telegram: функції лише формують вміст (HTML-текст для
parse_mode=HTML і PNG-байти), тож їх використовують і бот, і фоновий notifier.

Помилки, зрозумілі користувачу (замало даних, невідомий тікер), піднімаються
як UserError з готовим текстом потрібною мовою.
"""

import html
from dataclasses import dataclass
from datetime import date

import bot_charts
import classification
import clustering
import compare as compare_module
import correlation
import exports
import journal
import portfolio as portfolio_module
import spectral
import validation
from analysis import analyze
from config import ALL_TICKERS, ASSET_NAMES, DIGEST_HOUR_UTC
from i18n import asset_name, method_name, short_method_name, translate_error, tr


class UserError(Exception):
    """Помилка, текст якої можна показати користувачу."""


@dataclass
class Reply:
    text: str
    photo: bytes = None      # якщо задано -- text стає підписом до картинки


def disclaimer(lang: str) -> str:
    return tr(lang)("Увага: це навчальна розробка, а не фінансова порада.",
                    "Note: this is an educational project, not financial advice.")


def fmt(value: float, kind: str) -> str:
    """Формат числа: валюти -- 4 знаки; крипта від 1000 -- ціле з пробілами; решта -- 2 знаки."""
    if kind == "currency":
        return f"{value:.4f}"
    if value >= 1000:
        return f"{value:,.0f}".replace(",", " ")
    return f"{value:.2f}"


def money(value: float, decimals: int = 0) -> str:
    return f"{value:,.{decimals}f}".replace(",", " ")


def pct(value, digits: int = 2) -> str:
    return "—" if value is None else f"{value:+.{digits}f}%"


def arrow(value) -> str:
    return "•" if value is None else "▲" if value > 0 else "▼" if value < 0 else "•"


def rsi_label(value: float, lang: str) -> str:
    _ = tr(lang)
    if value >= 70:
        return _("перекупленість", "overbought")
    if value <= 30:
        return _("перепроданість", "oversold")
    return _("нейтральна зона", "neutral zone")


def _unknown_ticker(ticker: str, lang: str) -> UserError:
    _ = tr(lang)
    return UserError(_(f"Невідомий тікер {html.escape(ticker)}. Доступні: {', '.join(ALL_TICKERS)}",
                       f"Unknown ticker {html.escape(ticker)}. Available: {', '.join(ALL_TICKERS)}"))


def _check(ticker: str, lang: str):
    if ticker not in ALL_TICKERS:
        raise _unknown_ticker(ticker, lang)


def _analysis(ticker: str, lang: str) -> dict:
    _check(ticker, lang)
    a = analyze(ticker)
    if a is None:
        raise UserError(tr(lang)("Даних по цьому тікеру ще немає.", "No data for this ticker yet."))
    return a


def _guard(func, lang: str, *args):
    """Помилки аналітичних модулів -> UserError з їхнім текстом потрібною мовою."""
    try:
        return func(*args)
    except (ValueError, RuntimeError) as e:
        raise UserError(html.escape(translate_error(str(e), lang)))


def _dm(iso: str) -> str:
    return date.fromisoformat(iso).strftime("%d.%m")


def _name(a: dict, lang: str) -> str:
    return html.escape(asset_name(a["ticker"], a["name"], lang))


def _cur(a: dict, lang: str) -> str:
    return a["currency_label"] if lang == "uk" else ("USD" if a["kind"] == "crypto" else "UAH")


# ---------------------------------------------------------------------
# Окремий актив
# ---------------------------------------------------------------------

def price_text(ticker: str, lang: str = "uk") -> Reply:
    _ = tr(lang)
    a = _analysis(ticker, lang)
    return Reply(
        f"<b>{_name(a, lang)} ({ticker})</b>\n"
        f"{fmt(a['last_price'], a['kind'])} {_cur(a, lang)}\n"
        f"{arrow(a['change_1d_pct'])} {pct(a['change_1d_pct'])} {_('за добу', '24h')} · "
        f"{arrow(a['change_7d_pct'])} {pct(a['change_7d_pct'])} {_('за 7 днів', '7d')}\n"
        f"RSI {a['rsi']:.1f} — {rsi_label(a['rsi'], lang)}\n"
        f"{_('Станом на', 'As of')} {a['last_date']}")


def rsi_text(ticker: str, lang: str = "uk") -> Reply:
    _ = tr(lang)
    a = _analysis(ticker, lang)
    return Reply(f"<b>RSI {ticker}: {a['rsi']:.1f}</b> — {rsi_label(a['rsi'], lang)}\n"
                 + _("Перепроданість — нижче 30, перекупленість — вище 70.",
                     "Oversold below 30, overbought above 70."))


def analyze_text(ticker: str, lang: str = "uk") -> Reply:
    _ = tr(lang)
    a = _analysis(ticker, lang)
    if not a["metrics"]:
        raise UserError(_("Недостатньо даних для аналізу.", "Not enough data for analysis."))
    n = a["metrics"][0]["n_forecasts"]
    lines = [f"<b>{_name(a, lang)} ({ticker})</b>", "",
             _(f"Похибка прогнозу на добу вперед ({n} перевірок):", f"One-day-ahead forecast error ({n} checks):")]
    for m in a["metrics"]:
        mark = " ✅" if m["method"] == a["best_method"] else ""
        direction = "—" if m["accuracy_%"] is None else f"{m['accuracy_%']:.0f}%"
        ratio = ""
        if m["vs_naive"] is not None:
            ratio = _(f", {m['vs_naive']:.2f}× до наївного".replace(".", ","), f", {m['vs_naive']:.2f}× vs naive")
        lines.append(f"• {html.escape(method_name(m['method'], lang))}: MAPE {m['MAPE_%']:.2f}%, "
                     f"{_('напрямок', 'direction')} {direction}{ratio}{mark}")
    if not a["beats_naive"]:
        lines += ["", _("Жоден метод не точніший за наївний прогноз «завтра як сьогодні» — "
                        "для ринкових курсів на горизонті в добу це типова ситуація.",
                        "No method beats the naive \"tomorrow = today\" forecast - which is typical "
                        "for market rates at a one-day horizon.")]
    lines += ["", disclaimer(lang)]
    return Reply("\n".join(lines))


def forecast_text(ticker: str, lang: str = "uk") -> Reply:
    _ = tr(lang)
    a = _analysis(ticker, lang)
    f, k = a["forecast"], a["kind"]
    if not f:
        raise UserError(_("Недостатньо даних для прогнозу.", "Not enough data for a forecast."))
    band = f.get("band")
    rows = []
    for i, (d, v) in enumerate(zip(f["dates"], f["values"])):
        interval = f"{fmt(band['lower'][i], k)} – {fmt(band['upper'][i], k)}" if band else ""
        rows.append(f"{_dm(d)}  {fmt(v, k):>9}  {interval}")
    header = _("Дата   Прогноз    Інтервал 80 %", "Date   Forecast   80 % interval")
    lines = [_(f"<b>{_name(a, lang)} ({ticker}): прогноз на {len(f['values'])} днів</b>",
               f"<b>{_name(a, lang)} ({ticker}): {len(f['values'])}-day forecast</b>"),
             _("Метод", "Method") + f": {html.escape(method_name(f['method'], lang))} "
             + _("(найменша похибка в перевірці)", "(lowest error in the check)"), "",
             "<pre>" + html.escape(header + "\n" + "\n".join(rows)) + "</pre>"]
    if len(set(f["values"])) == 1:
        lines.append(_("Лінія пласка: найточнішим виявився метод «як сьогодні», тож невизначеність "
                       "показує лише інтервал, що розширюється з горизонтом.",
                       "The line is flat: the \"as today\" method turned out the most accurate, so uncertainty "
                       "is shown only by the interval that widens with the horizon."))
    lines += ["", disclaimer(lang)]
    return Reply("\n".join(lines))


def chart_png(ticker: str, lang: str = "uk") -> Reply:
    _ = tr(lang)
    a = _analysis(ticker, lang)
    f = a["forecast"]
    caption = f"<b>{_name(a, lang)} ({ticker})</b> · {fmt(a['last_price'], a['kind'])} {_cur(a, lang)}"
    if f:
        caption += "\n" + _("Прогноз", "Forecast") + f": {html.escape(method_name(f['method'], lang))}"
    return Reply(caption, photo=bot_charts.forecast_png(a, lang))


def validate_text(ticker: str, lang: str = "uk") -> Reply:
    """Перевірка прогнозів: точність на горизонтах 1/3/7 днів, значущість, покриття інтервалу."""
    _ = tr(lang)
    _check(ticker, lang)
    v = _guard(validation.validate, lang, ticker)
    hs = v["horizons"]
    mark = {"better": "★", "worse": "▼"}
    unit = _("д.", "d")
    rows = [f"{_('Метод', 'Method'):<14}" + "".join(f"{h} {unit}".rjust(9) for h in hs)]
    for m in v["methods"]:
        cells = ""
        for h in hs:
            x = m["by_horizon"][str(h)]
            sign = mark.get(x["verdict"], "") + ("★" if x["verdict"] == "better" and x["strong"] else "")
            cells += f"{x['mape']:>6.2f}{sign:<3}"
        rows.append(f"{short_method_name(m['method'], lang):<14}" + cells)
    best = next(m for m in v["methods"] if m["method"] == v["best_method"])
    kind = v["interval"]["default_kind"]
    covs = [best["by_horizon"][str(h)]["intervals"][kind]["coverage_%"] for h in hs]
    cover = " / ".join("—" if c is None else f"{c:.0f}" for c in covs)
    return Reply(
        _(f"<b>Перевірка прогнозів {ticker}</b>\nMAPE, %, на {v['n_targets']} днях; однакові цілі для всіх горизонтів.\n",
          f"<b>Forecast validation {ticker}</b>\nMAPE, %, over {v['n_targets']} days; same targets for all horizons.\n")
        + "<pre>" + html.escape("\n".join(rows)) + "</pre>"
        + _("★ — значуще точніший за наївний (Діболд–Маріано, p&lt;0,05), ★★ — і з поправкою на "
            "множинні порівняння, ▼ — значуще гірший; без позначки — різниця не значуща.\n\n",
            "★ — significantly more accurate than naive (Diebold–Mariano, p&lt;0.05), ★★ — also after "
            "multiple-comparison correction, ▼ — significantly worse; no mark — difference not significant.\n\n")
        + _(f"Інтервал 80 % ({html.escape(short_method_name(v['best_method'], lang))}): факт потрапив у смугу в "
            f"{cover} % випадків на горизонтах {'/'.join(map(str, hs))} дн. (заявлено 80; σ: {kind}, "
            f"найкраще калібрує {v['interval']['best_kind']}).",
            f"80 % interval ({html.escape(short_method_name(v['best_method'], lang))}): the actual value fell inside "
            f"the band in {cover} % of cases at horizons {'/'.join(map(str, hs))} d (nominal 80; σ: {kind}, "
            f"best calibrated: {v['interval']['best_kind']})."))


def journal_text(ticker: str, lang: str = "uk") -> Reply:
    _ = tr(lang)
    _check(ticker, lang)
    j = journal.summary(ticker)
    if not j["verified"]:
        since = _(f" (веду облік з {j['since']}, днів у журналі: {j['origins']})",
                  f" (logging since {j['since']}, days in the log: {j['origins']})") if j["since"] else ""
        return Reply(_(f"<b>Журнал прогнозів {ticker}</b>\nПрогнози записуються щодня{since}, а факт "
                       "підставляється, коли настає цільова дата. Перевірених прогнозів ще немає: для "
                       "горизонту 1 день перші результати з'являться через добу, для 7 днів — через тиждень.",
                       f"<b>Forecast log {ticker}</b>\nForecasts are recorded daily{since}, and the actual value "
                       "is filled in when the target date arrives. No verified forecasts yet: the first results "
                       "appear in a day for the 1-day horizon and in a week for 7 days."))
    lines = [_(f"<b>Журнал прогнозів {ticker}</b> (облік з {j['since']})",
               f"<b>Forecast log {ticker}</b> (since {j['since']})"),
             _("Реальна похибка «вперед», MAPE (у дужках — кількість перевірок):",
               "Real forward error, MAPE (number of checks in brackets):"), ""]
    for m in j["methods"]:
        parts = []
        for h in j["horizons"]:
            x = m["horizons"].get(str(h))
            if x:
                ratio = "" if x["vs_naive"] is None else f", {x['vs_naive']:.2f}×".replace(".", "," if lang == "uk" else ".")
                parts.append(f"{h} {_('д.', 'd')}: {x['mape']:.2f}% ({x['n']}{ratio})")
        if parts:
            lines.append(f"• {html.escape(method_name(m['method'], lang))}: " + " · ".join(parts))
    return Reply("\n".join(lines))


_CLASSIFIER_EN = {"Дерево рішень": "Decision tree", "k найближчих сусідів (k=5)": "k-nearest neighbors (k=5)",
                  "Наївний Баєс": "Naive Bayes"}


def classify_text(ticker: str, lang: str = "uk") -> Reply:
    _ = tr(lang)
    _check(ticker, lang)
    c = _guard(classification.classify_direction, lang, ticker)
    lines = [_(f"<b>Класифікація: чи зросте {ticker} завтра?</b>", f"<b>Classification: will {ticker} rise tomorrow?</b>"),
             _(f"Навчання на {c['n_train']} днях, перевірка на наступних {c['n_test']} "
               f"(зростання було в {c['share_up_test_%']:.1f}% днів).",
               f"Trained on {c['n_train']} days, tested on the next {c['n_test']} "
               f"(it rose on {c['share_up_test_%']:.1f}% of days)."), ""]
    for m in c["models"]:
        name = _CLASSIFIER_EN.get(m["model"], m["model"]) if lang == "en" else m["model"]
        lines.append(f"• {html.escape(name)}: accuracy {m['accuracy_%']:.1f}%, "
                     f"precision {m['precision_%']:.1f}%, recall {m['recall_%']:.1f}%, F1 {m['f1_%']:.1f}%")
    base = c["baseline"]
    base_class = _(base["class"], "up" if base["class"] == "зростання" else "down")
    lines += [_(f"• Еталон «завжди {base_class}»: accuracy {base['accuracy_%']:.1f}%",
                f"• Baseline \"always {base_class}\": accuracy {base['accuracy_%']:.1f}%"), "",
              _("Модель, що не перевершує еталон, нічого не додає до вгадування. Вибірка мала.",
                "A model that does not beat the baseline adds nothing to guessing. The sample is small.")]
    return Reply("\n".join(lines))


def spectrum_text(ticker: str, lang: str = "uk") -> Reply:
    _ = tr(lang)
    _check(ticker, lang)
    lines = [_(f"<b>Спектр {ticker}</b>", f"<b>Spectrum {ticker}</b>")]
    for field, title in (("price", _("ціна", "price")), ("volume", _("обсяг", "volume"))):
        s = _guard(spectral.spectrum, lang, ticker, field)
        unit = _("дн.", "d")
        peaks = ", ".join(f"{p['period_days']:.1f} {unit}" for p in s["peaks"]) or "—"
        weekly = ""
        if s["weekly_ratio"] is not None:
            weekly = _(f"; смуга 6–8 днів ×{s['weekly_ratio']:.1f} до медіани",
                       f"; 6–8 day band ×{s['weekly_ratio']:.1f} of the median")
            if s["weekly_ratio"] >= 5:
                weekly += _(" — імовірний тижневий цикл", " — a weekly cycle is likely")
        lines.append(f"• {title}: " + _("найсильніші періоди", "strongest periods") + f" {peaks}{weekly}")
    lines += ["", _("ДПФ після видалення сталої й лінійного тренду, вікно Ханна. "
                     "На коротких рядах піки на довгих періодах ненадійні.",
                     "DFT after removing the mean and linear trend, Hann window. "
                     "On short series, peaks at long periods are unreliable.")]
    return Reply("\n".join(lines))


# ---------------------------------------------------------------------
# По всіх активах
# ---------------------------------------------------------------------

def overview_text(lang: str = "uk", tickers: list = None) -> Reply:
    _ = tr(lang)
    rows = []
    for ticker in (tickers or ALL_TICKERS):
        a = analyze(ticker) if ticker in ALL_TICKERS else None
        if a is None:
            continue
        rows.append(f"{ticker:<5}{fmt(a['last_price'], a['kind']):>10} "
                    f"{pct(a['change_1d_pct'], 1):>7} {pct(a['change_7d_pct'], 1):>8} {a['rsi']:>5.0f}")
    if not rows:
        raise UserError(_("Даних ще немає.", "No data yet."))
    header = f"{_('Актив', 'Asset'):<5}{_('Ціна', 'Price'):>10} {_('1 д.', '1d'):>7} {_('7 д.', '7d'):>8} {'RSI':>5}"
    return Reply(_("<b>Огляд ринку</b>", "<b>Market overview</b>") + "\n<pre>"
                 + html.escape(header + "\n" + "\n".join(rows)) + "</pre>\n"
                 + _("Криптовалюти — у USD, валюти — у грн (курс НБУ).",
                     "Cryptocurrencies in USD, currencies in UAH (NBU rate)."))


def digest_text(lang: str = "uk", tickers: list = None) -> str:
    _ = tr(lang)
    return (_("☀️ <b>Щоденний огляд</b>", "☀️ <b>Daily digest</b>") + "\n"
            + overview_text(lang, tickers).text + f"\n\n{disclaimer(lang)}")


def corr_png(lang: str = "uk") -> Reply:
    _ = tr(lang)
    c = _guard(correlation.correlation_matrix, lang, "price", "returns")
    return Reply(_("<b>Кореляція добових приростів</b>\nНа значеннях цін корелює майже все, що має тренд, "
                   "тому тут — прирости.",
                   "<b>Correlation of daily returns</b>\nPrice levels correlate whenever there is a trend, "
                   "so returns are used here."), photo=bot_charts.corr_png(c, lang))


def clusters_text(lang: str = "uk") -> Reply:
    _ = tr(lang)
    c = _guard(clustering.cluster_assets, lang, 2)
    lines = [_("<b>Кластеризація криптоактивів (K-Means, k=2)</b>", "<b>Crypto asset clustering (K-Means, k=2)</b>"), ""]
    for x in c["clusters"]:
        lines.append(_(f"{x['id']}. {', '.join(x['members'])} — волатильність {x['volatility_%']:.2f}%, "
                       f"кореляція з BTC {x['corr_btc_returns']:.2f}",
                       f"{x['id']}. {', '.join(x['members'])} — volatility {x['volatility_%']:.2f}%, "
                       f"correlation with BTC {x['corr_btc_returns']:.2f}"))
    lines += ["", _(f"Силует: {c['silhouette']:.2f}. Ознаки: волатильність приростів і кореляція з BTC.",
                    f"Silhouette: {c['silhouette']:.2f}. Features: volatility of returns and correlation with BTC.")]
    return Reply("\n".join(lines))


def compare_reply(a: str, b: str, lang: str = "uk", days: int = 90) -> Reply:
    """Два активи на одному графіку з коротким підсумком."""
    _ = tr(lang)
    for t in (a, b):
        _check(t, lang)
    c = _guard(compare_module.compare, lang, a, b, days)
    corr = "—" if c["corr_returns"] is None else f"{c['corr_returns']:.2f}"
    text = (f"<b>{a} vs {b}</b> · {c['n']} " + _("днів", "days") + "\n"
            f"{a}: {pct(c['a_change_%'], 1)} · {b}: {pct(c['b_change_%'], 1)}\n"
            + _(f"Різниця: {c['outperformance_pp']:+.1f} п. п. на користь {a if c['outperformance_pp'] >= 0 else b}",
                f"Difference: {c['outperformance_pp']:+.1f} pp in favor of {a if c['outperformance_pp'] >= 0 else b}") + "\n"
            + _(f"Кореляція добових приростів: {corr}", f"Correlation of daily returns: {corr}"))
    return Reply(text, photo=bot_charts.compare_png(c, lang))


# ---------------------------------------------------------------------
# Портфель
# ---------------------------------------------------------------------

def portfolio_text(holdings: list, lang: str = "uk") -> Reply:
    _ = tr(lang)
    if not holdings:
        raise UserError(_("Портфель порожній. Додайте позицію: /hold <i>BTC 0.5</i> "
                          "(необов'язково — ціна купівлі: /hold <i>BTC 0.5 60000</i>).",
                          "The portfolio is empty. Add a position: /hold <i>BTC 0.5</i> "
                          "(optionally with the buy price: /hold <i>BTC 0.5 60000</i>)."))
    v = _guard(portfolio_module.valuation, lang, holdings)
    rows = [f"{_('Актив', 'Asset'):<5}{_('К-сть', 'Amount'):>10}{_('Вартість $', 'Value $'):>11}{_('Част.', 'Share'):>7}"]
    for p in v["positions"]:
        rows.append(f"{p['ticker']:<5}{p['amount']:>10g}{money(p['value_usd']):>11}{p['share_%']:>6.0f}%")
    ch = v["change_%"]
    unit = _("д.", "d")
    lines = [_("<b>Мій портфель</b>", "<b>My portfolio</b>"),
             "<pre>" + html.escape("\n".join(rows)) + "</pre>",
             f"<b>{money(v['total_usd'])} USD</b> · {money(v['total_uah'])} " + _("грн", "UAH"),
             _("Зміна вартості: ", "Value change: ")
             + " · ".join(f"{w} {unit}: {pct(ch[str(w)], 1)}" for w in (1, 7, 30)),
             _("(ретроспективно: поточні кількості за історичними цінами)",
               "(retrospective: current amounts at historical prices)")]
    pnl = [p for p in v["positions"] if p["pnl_%"] is not None]
    if pnl:
        lines += ["", _("<b>Прибуток/збиток відносно ціни купівлі:</b>", "<b>Profit/loss vs the buy price:</b>")]
        for p in pnl:
            lines.append(f"• {p['ticker']}: {pct(p['pnl_%'], 1)} ({p['pnl_abs']:+,.0f} {p['quote']})".replace(",", " "))
    lines += ["", disclaimer(lang)]
    return Reply("\n".join(lines))


def portfolio_chart(holdings: list, lang: str = "uk") -> Reply:
    _ = tr(lang)
    if not holdings:
        raise UserError(_("Портфель порожній.", "The portfolio is empty."))
    v = _guard(portfolio_module.valuation, lang, holdings)
    return Reply(_(f"<b>Вартість портфеля</b>: {money(v['total_usd'])} USD", f"<b>Portfolio value</b>: {money(v['total_usd'])} USD"),
                 photo=bot_charts.portfolio_png(v, lang))


# ---------------------------------------------------------------------
# Сповіщення
# ---------------------------------------------------------------------

def alert_label(ticker: str, metric: str, direction: str, target: float, window: int, lang: str) -> str:
    _ = tr(lang)
    sign = "≥" if direction == "above" else "≤"
    if metric == "rsi":
        return f"{ticker}: RSI {sign} {target:g}"
    if metric == "change":
        return f"{ticker}: " + _(f"зміна за {window} д.", f"change over {window}d") + f" {sign} {target:+g}%"
    kind = ASSET_NAMES[ticker][1]
    return f"{ticker}: " + _("ціна", "price") + f" {sign} {fmt(target, kind)}"


def alert_message(ticker: str, metric: str, direction: str, target: float, value: float,
                  window: int, lang: str) -> str:
    _ = tr(lang)
    kind = ASSET_NAMES[ticker][1]
    if metric == "rsi":
        return f"🔔 <b>{ticker}</b>: RSI {value:.1f} ({rsi_label(value, lang)}), " + _("поріг", "threshold") + f" {target:g}"
    if metric == "change":
        return (f"🔔 <b>{ticker}</b>: " + _(f"зміна за {window} д.", f"change over {window}d")
                + f" {value:+.2f}% (" + _("поріг", "threshold") + f" {target:+g}%)")
    verb = _("піднявся до", "rose to") if direction == "above" else _("опустився до", "fell to")
    return f"🔔 <b>{ticker}</b> {verb} {fmt(target, kind)}\n" + _("Зараз", "Now") + f": {fmt(value, kind)}"


# ---------------------------------------------------------------------
# Експорт
# ---------------------------------------------------------------------

def export_files(ticker: str, lang: str = "uk") -> list:
    """CSV-файли по активу: [(ім'я, байти)]. Для uk -- формат для Excel (; і десяткова кома)."""
    _check(ticker, lang)
    excel = lang == "uk"
    return [_guard(exports.export_csv, lang, kind, ticker, "price", "levels", None, lang, excel)
            for kind in ("history", "forecast", "metrics", "validation")]


def portfolio_export(holdings: list, lang: str = "uk"):
    return _guard(exports.export_csv, lang, "portfolio", None, "price", "levels", holdings, lang, lang == "uk")


def digest_hour_label() -> str:
    return f"{DIGEST_HOUR_UTC:02d}:00 UTC"
