"""
Телеграм-бот: меню на кнопках, команди, прогнози, графіки, портфель, сповіщення.
Інтерфейс двомовний (українська / англійська): мова обирається автоматично за
мовою Telegram користувача і змінюється командою /lang.

Запуск окремо:  python bot.py   (потрібна змінна BOT_TOKEN)
Разом з веб-сервером і збором даних:  python run.py   (рекомендовано)

Тексти й картинки формує bot_content.py, тут -- лише робота з Telegram:
команди, кнопки (inline-клавіатури) та дані користувача (мова, список активів,
портфель, підписки).
"""

import asyncio
import html
import io
import logging

from telegram import (BotCommand, InlineKeyboardButton, InlineKeyboardMarkup,
                      MenuButtonWebApp, Update, WebAppInfo)
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import (Application, ApplicationBuilder, CallbackQueryHandler,
                          CommandHandler, ContextTypes)

import bot_content as bc
import subscriptions
from alert_spec import AlertSyntaxError, parse_alert
from analysis import analyze
from config import ALL_TICKERS, BOT_TOKEN, MAX_ALERTS_PER_CHAT, WEBAPP_URL
from i18n import normalize_lang, tr

log = logging.getLogger(__name__)
MAX_HOLDINGS = 20

# Дії над одним активом: ключ -> ((підпис uk, підпис en), функція (ticker, lang) -> Reply)
TICKER_ACTIONS = {
    "price": (("💲 Курс", "💲 Rate"), bc.price_text),
    "forecast": (("🔮 Прогноз", "🔮 Forecast"), bc.forecast_text),
    "chart": (("🖼 Графік", "🖼 Chart"), bc.chart_png),
    "validate": (("✅ Перевірка", "✅ Validation"), bc.validate_text),
    "analyze": (("📊 Методи", "📊 Methods"), bc.analyze_text),
    "rsi": (("📉 RSI", "📉 RSI"), bc.rsi_text),
    "journal": (("📒 Журнал", "📒 Log"), bc.journal_text),
    "classify": (("🤖 Класифікація", "🤖 Classification"), bc.classify_text),
    "spectrum": (("🌊 Спектр", "🌊 Spectrum"), bc.spectrum_text),
}
EXPORT_LABEL = ("📥 CSV", "📥 CSV")

# Дії по всіх активах: (підписи, функція (lang) -> Reply)
GLOBAL_ACTIONS = {
    "corr": (("🔗 Кореляції", "🔗 Correlations"), bc.corr_png),
    "clusters": (("🧩 Кластери", "🧩 Clusters"), bc.clusters_text),
}

COMMANDS = [
    ("start", "Меню", "Menu"), ("help", "Усі команди", "All commands"),
    ("price", "Курс активу", "Asset rate"), ("forecast", "Прогноз на 7 днів з інтервалом", "7-day forecast with interval"),
    ("chart", "Графік з прогнозом", "Chart with forecast"), ("compare", "Огляд або порівняння двох активів", "Overview or two-asset comparison"),
    ("portfolio", "Мій портфель", "My portfolio"), ("hold", "Додати позицію в портфель", "Add a portfolio position"),
    ("watchlist", "Мій список активів", "My asset list"), ("watch", "Додати в мій список", "Add to my list"),
    ("alert", "Сповіщення: ціна, % або RSI", "Alert: price, % or RSI"), ("alerts", "Мої сповіщення", "My alerts"),
    ("subscribe", "Щоденний огляд", "Daily digest"), ("export", "Експорт у CSV", "Export to CSV"),
    ("validate", "Перевірка прогнозів", "Forecast validation"), ("analyze", "Порівняння методів", "Method comparison"),
    ("rsi", "Індекс відносної сили", "Relative strength index"), ("corr", "Кореляції активів", "Asset correlations"),
    ("journal", "Реальна точність прогнозів", "Real forecast accuracy"), ("classify", "Чи зросте курс завтра", "Will it rise tomorrow"),
    ("spectrum", "Спектральний аналіз", "Spectral analysis"), ("clusters", "Кластеризація активів", "Asset clustering"),
    ("lang", "Мова / Language", "Language"), ("app", "Міні-застосунок", "Mini app"),
]


def _label(pair, lang) -> str:
    return pair[1] if lang == "en" else pair[0]


# ---------------------------------------------------------------------
# Допоміжне
# ---------------------------------------------------------------------

async def _lang(update: Update) -> str:
    """Мова чату: збережена, а за першого звернення -- за мовою Telegram користувача."""
    chat_id = update.effective_chat.id
    lang = subscriptions.get_lang(chat_id)
    if not lang:
        user = update.effective_user
        lang = normalize_lang(user.language_code if user else None)
        subscriptions.set_lang(chat_id, lang)
    return lang


def _btn(text: str, data: str) -> InlineKeyboardButton:
    return InlineKeyboardButton(text, callback_data=data)


def _webapp_row(lang: str):
    if not WEBAPP_URL:
        return []
    return [[InlineKeyboardButton(tr(lang)("📊 Відкрити аналітику", "📊 Open analytics"), web_app=WebAppInfo(url=WEBAPP_URL))]]


def _chunks(items: list, size: int) -> list:
    return [items[i:i + size] for i in range(0, len(items), size)]


def _menu_btn(lang: str) -> InlineKeyboardButton:
    return _btn(tr(lang)("⬅ Меню", "⬅ Menu"), "m:menu")


# ---------------------------------------------------------------------
# Клавіатури
# ---------------------------------------------------------------------

def main_menu(lang: str) -> InlineKeyboardMarkup:
    _ = tr(lang)
    rows = [
        [_btn(_("💲 Курс", "💲 Rate"), "p:price"), _btn(_("🔮 Прогноз", "🔮 Forecast"), "p:forecast"),
         _btn(_("🖼 Графік", "🖼 Chart"), "p:chart")],
        [_btn(_("📊 Огляд ринку", "📊 Overview"), "g:overview"), _btn(_("⚖ Порівняти", "⚖ Compare"), "p:cmp"),
         _btn(_("🔗 Кореляції", "🔗 Correlations"), "g:corr")],
        [_btn(_("💼 Портфель", "💼 Portfolio"), "g:portfolio"), _btn(_("⭐ Мій список", "⭐ My list"), "g:watchlist")],
        [_btn(_("🧪 Дослідження", "🧪 Research"), "m:research"), _btn(_("🔔 Сповіщення", "🔔 Alerts"), "m:alerts")],
        [_btn(_("🌐 Мова / Language", "🌐 Language / Мова"), "m:lang")],
    ] + _webapp_row(lang)
    return InlineKeyboardMarkup(rows)


def research_menu(lang: str) -> InlineKeyboardMarkup:
    _ = tr(lang)
    return InlineKeyboardMarkup([
        [_btn(_label(TICKER_ACTIONS["validate"][0], lang), "p:validate"), _btn(_label(TICKER_ACTIONS["journal"][0], lang), "p:journal")],
        [_btn(_label(TICKER_ACTIONS["analyze"][0], lang), "p:analyze"), _btn(_label(TICKER_ACTIONS["rsi"][0], lang), "p:rsi")],
        [_btn(_label(TICKER_ACTIONS["classify"][0], lang), "p:classify"), _btn(_label(TICKER_ACTIONS["spectrum"][0], lang), "p:spectrum")],
        [_btn(_label(GLOBAL_ACTIONS["clusters"][0], lang), "g:clusters"), _btn(_("📥 Експорт CSV", "📥 Export CSV"), "p:export")],
        [_menu_btn(lang)],
    ])


def alerts_menu(chat_id: int, lang: str) -> InlineKeyboardMarkup:
    _ = tr(lang)
    on = subscriptions.is_subscribed(chat_id)
    return InlineKeyboardMarkup([
        [_btn(_("🔕 Вимкнути щоденний огляд", "🔕 Turn off the daily digest") if on
              else _("☀️ Щоденний огляд", "☀️ Daily digest"), "s:toggle")],
        [_btn(_("📋 Мої сповіщення", "📋 My alerts"), "s:list")],
        [_menu_btn(lang)],
    ])


def lang_menu() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[_btn("🇺🇦 Українська", "l:uk"), _btn("🇬🇧 English", "l:en")]])


def ticker_picker(action: str, lang: str, prefix: str = "a") -> InlineKeyboardMarkup:
    buttons = [_btn(t, f"{prefix}:{action}:{t}") for t in ALL_TICKERS]
    return InlineKeyboardMarkup(_chunks(buttons, 3) + [[_menu_btn(lang)]])


def ticker_keyboard(action: str, ticker: str, lang: str, chat_id: int) -> InlineKeyboardMarkup:
    """Під відповіддю про актив: інші дії над ним, інші активи для тієї ж дії, список, експорт, меню."""
    _ = tr(lang)
    others = [_btn(_label(label, lang), f"a:{key}:{ticker}")
              for key, (label, _fn) in TICKER_ACTIONS.items() if key != action]
    rows = _chunks(others, 3)
    rows += _chunks([_btn(t, f"a:{action}:{t}") for t in ALL_TICKERS if t != ticker], 4)
    starred = ticker in subscriptions.list_watch(chat_id)
    rows.append([_btn(_("★ У списку", "★ In my list") if starred else _("☆ У мій список", "☆ Add to my list"), f"w:{action}:{ticker}"),
                 _btn(_label(EXPORT_LABEL, lang), f"x:{ticker}"), _menu_btn(lang)])
    return InlineKeyboardMarkup(rows)


def back_keyboard(lang: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[_menu_btn(lang)]])


def portfolio_keyboard(lang: str) -> InlineKeyboardMarkup:
    _ = tr(lang)
    return InlineKeyboardMarkup([[_btn(_("📈 Графік вартості", "📈 Value chart"), "g:pfchart"),
                                  _btn(_("📥 CSV", "📥 CSV"), "x:portfolio")], [_menu_btn(lang)]])


# ---------------------------------------------------------------------
# Відправка відповідей
# ---------------------------------------------------------------------

async def _build(builder, *args) -> bc.Reply:
    """Виконує важкий побудовник у потоці, щоб не блокувати цикл подій бота."""
    try:
        return await asyncio.to_thread(builder, *args)
    except bc.UserError as e:
        return bc.Reply(str(e))


async def _send(message, reply: bc.Reply, markup=None, edit: bool = False):
    """Надсилає (або, для кнопок, редагує) повідомлення; картинки завжди нові."""
    if reply.photo:
        await message.reply_photo(photo=reply.photo, caption=reply.text[:1000],
                                  parse_mode=ParseMode.HTML, reply_markup=markup)
        return
    if edit:
        try:
            await message.edit_text(reply.text, parse_mode=ParseMode.HTML, reply_markup=markup)
            return
        except BadRequest as e:
            if "not modified" in str(e).lower():
                return
            # повідомлення було картинкою або надто старе -- надішлемо нове
    await message.reply_text(reply.text, parse_mode=ParseMode.HTML, reply_markup=markup)


async def _do_ticker(message, action: str, ticker: str, lang: str, chat_id: int, edit: bool = False):
    if ticker not in ALL_TICKERS:
        await message.reply_text(tr(lang)(f"Невідомий тікер {html.escape(ticker)}. Доступні: {', '.join(ALL_TICKERS)}",
                                          f"Unknown ticker {html.escape(ticker)}. Available: {', '.join(ALL_TICKERS)}"),
                                 parse_mode=ParseMode.HTML)
        return
    reply = await _build(TICKER_ACTIONS[action][1], ticker, lang)
    await _send(message, reply, ticker_keyboard(action, ticker, lang, chat_id), edit)


async def _do_overview(message, lang: str, chat_id: int, mine: bool = False, edit: bool = False):
    tickers = subscriptions.list_watch(chat_id) if mine else None
    if mine and not tickers:
        await _send(message, bc.Reply(tr(lang)("Ваш список порожній. Додайте активи: /watch <i>BTC ETH</i> або кнопкою «☆» під відповіддю про актив.",
                                               "Your list is empty. Add assets: /watch <i>BTC ETH</i> or the ☆ button under an asset reply.")),
                    back_keyboard(lang), edit)
        return
    reply = await _build(bc.overview_text, lang, tickers)
    await _send(message, reply, back_keyboard(lang), edit)


async def _do_global(message, action: str, lang: str, edit: bool = False):
    reply = await _build(GLOBAL_ACTIONS[action][1], lang)
    await _send(message, reply, back_keyboard(lang), edit)


async def _do_compare(message, a: str, b: str, lang: str):
    reply = await _build(bc.compare_reply, a, b, lang)
    await _send(message, reply, back_keyboard(lang))


async def _do_portfolio(message, chat_id: int, lang: str, chart: bool = False, edit: bool = False):
    holdings = subscriptions.list_holdings(chat_id)
    reply = await _build(bc.portfolio_chart if chart else bc.portfolio_text, holdings, lang)
    await _send(message, reply, portfolio_keyboard(lang) if holdings else back_keyboard(lang), edit and not chart)


async def _do_export(message, target: str, chat_id: int, lang: str):
    """Надсилає CSV-файли: по активу (4 файли) або портфеля (1 файл)."""
    try:
        if target == "portfolio":
            holdings = subscriptions.list_holdings(chat_id)
            if not holdings:
                raise bc.UserError(tr(lang)("Портфель порожній.", "The portfolio is empty."))
            files = [await asyncio.to_thread(bc.portfolio_export, holdings, lang)]
        else:
            files = await asyncio.to_thread(bc.export_files, target, lang)
    except bc.UserError as e:
        await message.reply_text(str(e), parse_mode=ParseMode.HTML)
        return
    for name, data in files:
        await message.reply_document(document=io.BytesIO(data), filename=name)


# ---------------------------------------------------------------------
# Команди
# ---------------------------------------------------------------------

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    _ = tr(lang)
    text = (_("Привіт! Я аналізую курси криптовалют і валют, прогнозую їх кількома методами "
              "та показую, наскільки цим прогнозам можна вірити.\n\nОберіть дію кнопкою або скористайтесь /help.\n",
              "Hi! I analyse cryptocurrency and currency rates, forecast them with several methods "
              "and show how far these forecasts can be trusted.\n\nPick an action below or use /help.\n")
            + bc.disclaimer(lang))
    if not WEBAPP_URL:
        text += _("\n\n(Міні-застосунок не налаштовано: задайте WEBAPP_URL.)", "\n\n(The mini app is not configured: set WEBAPP_URL.)")
    await update.message.reply_text(text, reply_markup=main_menu(lang))


def _help_text(lang: str) -> str:
    _ = tr(lang)
    return _(
        "<b>Команди</b>\n"
        "/price <i>BTC</i> — курс і зміна за добу та 7 днів\n"
        "/forecast <i>BTC</i> — прогноз на 7 днів з інтервалом 80 %\n"
        "/chart <i>BTC</i> — графік з трендом і прогнозом\n"
        "/compare — огляд активів (або мого списку); /compare <i>BTC ETH</i> — два активи на одному графіку\n"
        "/portfolio — мій портфель; /hold <i>BTC 0.5 [ціна купівлі]</i> — задати позицію (0 — видалити)\n"
        "/watch <i>BTC ETH</i>, /unwatch <i>BTC</i>, /watchlist — мій список активів\n"
        "/alert <i>BTC 80000</i> — ціна; /alert <i>BTC +5%</i> — зміна за добу; /alert <i>BTC -5% 7d</i> — за 7 днів; "
        "/alert <i>BTC rsi&lt;30</i> — RSI\n"
        "/alerts — мої сповіщення; /delalert <i>№</i> — видалити\n"
        "/subscribe, /unsubscribe — щоденний огляд о {digest}\n"
        "/export <i>BTC</i> — таблиці в CSV (/export <i>portfolio</i> — портфель)\n"
        "/validate, /analyze, /rsi, /journal, /classify, /spectrum <i>BTC</i>, /corr, /clusters — дослідження\n"
        "/lang — мова; /app — міні-застосунок\n\n"
        "Якщо тікер не вказати, бот запропонує вибрати його кнопкою.\nТікери: {tickers}\n{disclaimer}",
        "<b>Commands</b>\n"
        "/price <i>BTC</i> — rate and 24h / 7d change\n"
        "/forecast <i>BTC</i> — 7-day forecast with an 80 % interval\n"
        "/chart <i>BTC</i> — chart with trend and forecast\n"
        "/compare — overview of assets (or my list); /compare <i>BTC ETH</i> — two assets on one chart\n"
        "/portfolio — my portfolio; /hold <i>BTC 0.5 [buy price]</i> — set a position (0 removes it)\n"
        "/watch <i>BTC ETH</i>, /unwatch <i>BTC</i>, /watchlist — my asset list\n"
        "/alert <i>BTC 80000</i> — price; /alert <i>BTC +5%</i> — 24h change; /alert <i>BTC -5% 7d</i> — 7-day change; "
        "/alert <i>BTC rsi&lt;30</i> — RSI\n"
        "/alerts — my alerts; /delalert <i>№</i> — delete\n"
        "/subscribe, /unsubscribe — daily digest at {digest}\n"
        "/export <i>BTC</i> — tables as CSV (/export <i>portfolio</i> — the portfolio)\n"
        "/validate, /analyze, /rsi, /journal, /classify, /spectrum <i>BTC</i>, /corr, /clusters — research\n"
        "/lang — language; /app — mini app\n\n"
        "If you omit the ticker, the bot offers buttons to pick one.\nTickers: {tickers}\n{disclaimer}"
    ).format(tickers=", ".join(ALL_TICKERS), disclaimer=bc.disclaimer(lang), digest=bc.digest_hour_label())


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    await update.message.reply_text(_help_text(lang), parse_mode=ParseMode.HTML, reply_markup=back_keyboard(lang))


async def lang_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🌐 Оберіть мову / Choose a language:", reply_markup=lang_menu())


async def app_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/app — відкрити міні-застосунок."""
    lang = await _lang(update)
    _ = tr(lang)
    if not WEBAPP_URL:
        await update.message.reply_text(_("Міні-застосунок не налаштовано: задайте WEBAPP_URL (див. README).",
                                          "The mini app is not configured: set WEBAPP_URL (see README)."))
        return
    await update.message.reply_text(_("Відкрийте аналітику:", "Open the analytics:"),
                                    reply_markup=InlineKeyboardMarkup(_webapp_row(lang)))


def ticker_command(action: str):
    """Створює обробник команди виду /price BTC; без тікера пропонує кнопки."""
    async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
        lang = await _lang(update)
        if not context.args:
            await update.message.reply_text(tr(lang)("Оберіть актив", "Choose an asset") + f" ({_label(TICKER_ACTIONS[action][0], lang)}):",
                                            reply_markup=ticker_picker(action, lang))
            return
        await _do_ticker(update.message, action, context.args[0].upper(), lang, update.effective_chat.id)
    return handler


def global_command(action: str):
    async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await _do_global(update.message, action, await _lang(update))
    return handler


async def compare_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/compare — огляд активів; /compare BTC ETH — два активи на одному графіку."""
    lang = await _lang(update)
    if len(context.args) >= 2:
        await _do_compare(update.message, context.args[0].upper(), context.args[1].upper(), lang)
    else:
        await _do_overview(update.message, lang, update.effective_chat.id)


# ---------------------------------------------------------------------
# Список активів і портфель
# ---------------------------------------------------------------------

async def watch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    _ = tr(lang)
    chat_id = update.effective_chat.id
    tickers = [a.upper() for a in context.args]
    good = [t for t in tickers if t in ALL_TICKERS]
    bad = [t for t in tickers if t not in ALL_TICKERS]
    if not tickers:
        await update.message.reply_text(_("Формат: /watch <i>BTC ETH</i>", "Usage: /watch <i>BTC ETH</i>"), parse_mode=ParseMode.HTML)
        return
    for t in good:
        subscriptions.add_watch(chat_id, t)
    text = _("⭐ Мій список: ", "⭐ My list: ") + (", ".join(subscriptions.list_watch(chat_id)) or "—")
    if bad:
        text += _(f"\nНевідомі тікери: {html.escape(', '.join(bad))}", f"\nUnknown tickers: {html.escape(', '.join(bad))}")
    await update.message.reply_text(text)


async def unwatch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    chat_id = update.effective_chat.id
    for t in context.args:
        subscriptions.remove_watch(chat_id, t.upper())
    await update.message.reply_text(tr(lang)("⭐ Мій список: ", "⭐ My list: ") + (", ".join(subscriptions.list_watch(chat_id)) or "—"))


async def watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _do_overview(update.message, await _lang(update), update.effective_chat.id, mine=True)


def _number(text: str):
    try:
        value = float(text.replace(",", ".").replace("$", "").replace(" ", ""))
    except ValueError:
        return None
    return value if value >= 0 else None


async def hold(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/hold BTC 0.5 [ціна купівлі] — задати кількість активу в портфелі (0 видаляє позицію)."""
    lang = await _lang(update)
    _ = tr(lang)
    chat_id = update.effective_chat.id
    args = context.args
    usage = _("Формат: /hold <i>BTC 0.5</i> або /hold <i>BTC 0.5 60000</i> (з ціною купівлі). 0 — видалити позицію.",
              "Usage: /hold <i>BTC 0.5</i> or /hold <i>BTC 0.5 60000</i> (with the buy price). 0 removes the position.")
    if len(args) not in (2, 3):
        await update.message.reply_text(usage, parse_mode=ParseMode.HTML)
        return
    ticker, amount = args[0].upper(), _number(args[1])
    cost = _number(args[2]) if len(args) == 3 else None
    if ticker not in ALL_TICKERS or amount is None or (len(args) == 3 and (cost is None or cost <= 0)):
        await update.message.reply_text(_(f"Не розумію параметри. Тікери: {', '.join(ALL_TICKERS)}.\n", f"I do not understand the parameters. Tickers: {', '.join(ALL_TICKERS)}.\n") + usage,
                                        parse_mode=ParseMode.HTML)
        return
    if amount > 0 and ticker not in [h[0] for h in subscriptions.list_holdings(chat_id)] \
            and len(subscriptions.list_holdings(chat_id)) >= MAX_HOLDINGS:
        await update.message.reply_text(_(f"Ліміт позицій: {MAX_HOLDINGS}.", f"Position limit: {MAX_HOLDINGS}."))
        return
    subscriptions.set_holding(chat_id, ticker, amount, cost)
    note = _(f"Позицію {ticker} видалено.", f"Position {ticker} removed.") if amount == 0 \
        else _(f"Збережено: {ticker} × {amount:g}", f"Saved: {ticker} × {amount:g}")
    await update.message.reply_text(note, reply_markup=portfolio_keyboard(lang))


async def portfolio_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await _do_portfolio(update.message, update.effective_chat.id, await _lang(update))


async def export_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    if not context.args:
        await update.message.reply_text(tr(lang)("Оберіть актив", "Choose an asset") + " (CSV):",
                                        reply_markup=ticker_picker("export", lang, prefix="xp"))
        return
    target = context.args[0]
    await _do_export(update.message, "portfolio" if target.lower() == "portfolio" else target.upper(),
                     update.effective_chat.id, lang)


# ---------------------------------------------------------------------
# Підписки та сповіщення
# ---------------------------------------------------------------------

async def subscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    _ = tr(lang)
    if subscriptions.add_subscriber(update.effective_chat.id):
        text = _(f"☀️ Готово: щодня о {bc.digest_hour_label()} надсилатиму огляд ринку. Вимкнути — /unsubscribe.",
                 f"☀️ Done: I will send a market digest every day at {bc.digest_hour_label()}. Turn off with /unsubscribe.")
    else:
        text = _("Ви вже підписані на щоденний огляд. Вимкнути — /unsubscribe.",
                 "You are already subscribed to the daily digest. Turn off with /unsubscribe.")
    await update.message.reply_text(text)


async def unsubscribe(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    removed = subscriptions.remove_subscriber(update.effective_chat.id)
    await update.message.reply_text(tr(lang)("Щоденний огляд вимкнено." if removed else "Ви не були підписані.",
                                            "The daily digest is off." if removed else "You were not subscribed."))


def _alert_usage(lang: str) -> str:
    return tr(lang)(
        "Приклади:\n/alert <i>BTC 80000</i> — ціна\n/alert <i>BTC +5%</i> — зростання за добу\n"
        "/alert <i>BTC -5% 7d</i> — падіння за 7 днів\n/alert <i>BTC rsi&lt;30</i> — RSI нижче 30\n/alert <i>BTC rsi&gt;70</i> — RSI вище 70",
        "Examples:\n/alert <i>BTC 80000</i> — price\n/alert <i>BTC +5%</i> — rise over 24h\n"
        "/alert <i>BTC -5% 7d</i> — fall over 7 days\n/alert <i>BTC rsi&lt;30</i> — RSI below 30\n/alert <i>BTC rsi&gt;70</i> — RSI above 70")


async def alert(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/alert — сповіщення про ціну, зміну у % або RSI."""
    lang = await _lang(update)
    _ = tr(lang)
    chat_id = update.effective_chat.id
    try:
        spec = parse_alert(context.args)
    except AlertSyntaxError as e:
        reason = {"ticker": _(f"Невідомий тікер. Доступні: {', '.join(ALL_TICKERS)}.\n", f"Unknown ticker. Available: {', '.join(ALL_TICKERS)}.\n"),
                  "value": _("Недопустиме значення.\n", "Invalid value.\n")}.get(e.code, "")
        await update.message.reply_text(reason + _alert_usage(lang), parse_mode=ParseMode.HTML)
        return
    if subscriptions.count_active_alerts(chat_id) >= MAX_ALERTS_PER_CHAT:
        await update.message.reply_text(_(f"Досягнуто ліміт: {MAX_ALERTS_PER_CHAT} активних сповіщень. Видаліть зайві: /alerts.",
                                          f"Limit reached: {MAX_ALERTS_PER_CHAT} active alerts. Delete some: /alerts."))
        return
    a = await asyncio.to_thread(analyze, spec.ticker)
    if a is None:
        await update.message.reply_text(_("Даних по цьому тікеру ще немає.", "No data for this ticker yet."))
        return

    note = ""
    if spec.metric == "price":
        if spec.target == a["last_price"]:
            await update.message.reply_text(_("Ціль збігається з поточним значенням — вкажіть інше.", "The target equals the current value — pick another."))
            return
        spec.direction = "above" if spec.target > a["last_price"] else "below"
        current = f"{_('зараз', 'now')} {bc.fmt(a['last_price'], a['kind'])}"
    elif spec.metric == "rsi":
        current = f"{_('зараз', 'now')} RSI {a['rsi']:.1f}"
        if (spec.direction == "above" and a["rsi"] >= spec.target) or (spec.direction == "below" and a["rsi"] <= spec.target):
            note = _("\n⚠ Умова вже виконується — сповіщення прийде при найближчій перевірці.",
                     "\n⚠ The condition already holds — the alert will fire at the next check.")
    else:
        key = "change_1d_pct" if spec.window == 1 else "change_7d_pct" if spec.window == 7 else None
        current = f"{_('зараз', 'now')} {bc.pct(a[key])}" if key and a.get(key) is not None else ""
    subscriptions.add_alert(chat_id, spec.ticker, spec.direction, spec.target, spec.metric, spec.window)
    label = bc.alert_label(spec.ticker, spec.metric, spec.direction, spec.target, spec.window, lang)
    await update.message.reply_text(_(f"🔔 Повідомлю, коли {label}", f"🔔 I will notify you when {label}")
                                    + (f" ({current})" if current else "") + note
                                    + _("\nПеревірка йде раз на кілька хвилин; сповіщення спрацьовує один раз.",
                                        "\nChecks run every few minutes; an alert fires once."))


def _alerts_view(chat_id: int, lang: str):
    _ = tr(lang)
    rows = subscriptions.list_alerts(chat_id)
    if not rows:
        return (_("Активних сповіщень немає. Створити: /alert <i>BTC 80000</i>.", "No active alerts. Create one: /alert <i>BTC 80000</i>."),
                back_keyboard(lang))
    lines = [_("<b>Мої сповіщення</b>", "<b>My alerts</b>")]
    buttons = []
    for alert_id, ticker, metric, direction, target, window in rows:
        lines.append(f"№{alert_id}: " + bc.alert_label(ticker, metric, direction, target, window, lang))
        buttons.append(_btn(f"🗑 №{alert_id}", f"d:{alert_id}"))
    return "\n".join(lines), InlineKeyboardMarkup(_chunks(buttons, 4) + [[_menu_btn(lang)]])


async def alerts(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    text, markup = _alerts_view(update.effective_chat.id, lang)
    await update.message.reply_text(text, parse_mode=ParseMode.HTML, reply_markup=markup)


async def delalert(update: Update, context: ContextTypes.DEFAULT_TYPE):
    lang = await _lang(update)
    _ = tr(lang)
    if len(context.args) != 1 or not context.args[0].lstrip("№#").isdigit():
        await update.message.reply_text(_("Формат: /delalert <i>№</i> (номер зі списку /alerts).", "Usage: /delalert <i>№</i> (number from /alerts)."),
                                        parse_mode=ParseMode.HTML)
        return
    deleted = subscriptions.delete_alert(update.effective_chat.id, int(context.args[0].lstrip("№#")))
    await update.message.reply_text(_("Сповіщення видалено.", "Alert deleted.") if deleted else _("Такого сповіщення немає.", "No such alert."))


# ---------------------------------------------------------------------
# Кнопки
# ---------------------------------------------------------------------

async def on_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    message, chat_id = query.message, update.effective_chat.id
    kind, _sep, rest = query.data.partition(":")

    if kind == "l" and rest in ("uk", "en"):                          # вибір мови
        subscriptions.set_lang(chat_id, rest)
        lang = rest
        await _send(message, bc.Reply(tr(lang)("Мову змінено на українську.", "Language set to English.")), main_menu(lang), edit=True)
        return
    lang = await _lang(update)
    _ = tr(lang)

    if kind == "m":                                                   # меню
        if rest == "research":
            await _send(message, bc.Reply(_("🧪 <b>Дослідження</b>\nОберіть, що показати:", "🧪 <b>Research</b>\nChoose what to show:")), research_menu(lang), edit=True)
        elif rest == "alerts":
            await _send(message, bc.Reply(_("🔔 <b>Сповіщення</b>\nЩоденний огляд і алерти (створюються командою /alert: ціна, % або RSI).",
                                            "🔔 <b>Alerts</b>\nDaily digest and alerts (create with /alert: price, % or RSI).")),
                        alerts_menu(chat_id, lang), edit=True)
        elif rest == "lang":
            await _send(message, bc.Reply("🌐 Оберіть мову / Choose a language:"), lang_menu(), edit=True)
        else:
            await _send(message, bc.Reply(_("Оберіть дію:", "Choose an action:")), main_menu(lang), edit=True)
    elif kind == "p":                                                 # вибір активу для дії
        if rest == "cmp":
            await _send(message, bc.Reply(_("Оберіть перший актив:", "Choose the first asset:")), ticker_picker("cmp", lang, prefix="c1"), edit=True)
        elif rest == "export":
            await _send(message, bc.Reply(_("Оберіть актив (CSV):", "Choose an asset (CSV):")), ticker_picker("export", lang, prefix="xp"), edit=True)
        elif rest in TICKER_ACTIONS:
            await _send(message, bc.Reply(_("Оберіть актив", "Choose an asset") + f" ({_label(TICKER_ACTIONS[rest][0], lang)}):"),
                        ticker_picker(rest, lang), edit=True)
    elif kind == "c1":                                                # порівняння: перший актив обрано
        first = rest.split(":")[-1]
        buttons = [_btn(t, f"c2:{first}:{t}") for t in ALL_TICKERS if t != first]
        await _send(message, bc.Reply(_(f"{first} vs … Оберіть другий актив:", f"{first} vs … Choose the second asset:")),
                    InlineKeyboardMarkup(_chunks(buttons, 3) + [[_menu_btn(lang)]]), edit=True)
    elif kind == "c2":
        _c, first, second = query.data.split(":")
        await _do_compare(message, first, second, lang)
    elif kind == "a":                                                 # дія над активом
        action, _sep2, ticker = rest.partition(":")
        if action in TICKER_ACTIONS:
            await _do_ticker(message, action, ticker, lang, chat_id, edit=True)
    elif kind == "xp":                                                # CSV: актив обрано в списку
        await _do_export(message, rest.split(":")[-1], chat_id, lang)
    elif kind == "x":                                                 # CSV за кнопкою під відповіддю
        await _do_export(message, rest, chat_id, lang)
    elif kind == "w":                                                 # додати/прибрати актив зі списку
        action, _sep2, ticker = rest.partition(":")
        if ticker in ALL_TICKERS and action in TICKER_ACTIONS:
            if ticker in subscriptions.list_watch(chat_id):
                subscriptions.remove_watch(chat_id, ticker)
            else:
                subscriptions.add_watch(chat_id, ticker)
            try:
                await message.edit_reply_markup(reply_markup=ticker_keyboard(action, ticker, lang, chat_id))
            except BadRequest:
                pass
    elif kind == "g":                                                 # дії по всіх активах
        if rest == "overview":
            await _do_overview(message, lang, chat_id, edit=True)
        elif rest == "watchlist":
            await _do_overview(message, lang, chat_id, mine=True, edit=True)
        elif rest == "portfolio":
            await _do_portfolio(message, chat_id, lang, edit=True)
        elif rest == "pfchart":
            await _do_portfolio(message, chat_id, lang, chart=True)
        elif rest in GLOBAL_ACTIONS:
            await _do_global(message, rest, lang, edit=True)
    elif kind == "s":                                                 # підписки
        if rest == "toggle":
            if subscriptions.is_subscribed(chat_id):
                subscriptions.remove_subscriber(chat_id)
            else:
                subscriptions.add_subscriber(chat_id)
            await _send(message, bc.Reply(_("🔔 <b>Сповіщення</b>\nНалаштування оновлено.", "🔔 <b>Alerts</b>\nSettings updated.")),
                        alerts_menu(chat_id, lang), edit=True)
        elif rest == "list":
            text, markup = _alerts_view(chat_id, lang)
            await _send(message, bc.Reply(text), markup, edit=True)
    elif kind == "d" and rest.isdigit():                              # видалення сповіщення
        subscriptions.delete_alert(chat_id, int(rest))
        text, markup = _alerts_view(chat_id, lang)
        await _send(message, bc.Reply(text), markup, edit=True)


async def on_error(update, context: ContextTypes.DEFAULT_TYPE):
    """Помилка в обробнику не повинна зупиняти бота; користувачу -- коротке пояснення."""
    log.exception("Помилка в обробнику", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text("Щось пішло не так. Спробуйте ще раз пізніше. / Something went wrong, please try again later.")
        except Exception:  # noqa: BLE001
            pass


async def _post_init(app: Application):
    """Список команд («/» меню) двома мовами і синя кнопка меню «Аналітика» біля поля вводу."""
    try:
        await app.bot.set_my_commands([BotCommand(n, uk) for n, uk, _en in COMMANDS])
        await app.bot.set_my_commands([BotCommand(n, en) for n, _uk, en in COMMANDS], language_code="en")
    except Exception as e:  # noqa: BLE001 -- бот має працювати й без цього
        print(f"[УВАГА] Не вдалося встановити список команд: {e}")
    if not WEBAPP_URL:
        return
    try:
        await app.bot.set_chat_menu_button(
            menu_button=MenuButtonWebApp(text="Аналітика / Analytics", web_app=WebAppInfo(url=WEBAPP_URL)))
    except Exception as e:  # noqa: BLE001 -- бот має працювати й без кнопки меню
        print(f"[УВАГА] Не вдалося встановити кнопку меню: {e}")


def build_app() -> Application:
    if not BOT_TOKEN:
        raise SystemExit("Не задано BOT_TOKEN. Див. README.md.")
    app = ApplicationBuilder().token(BOT_TOKEN).post_init(_post_init).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("lang", lang_command))
    app.add_handler(CommandHandler("app", app_command))
    for action in TICKER_ACTIONS:
        app.add_handler(CommandHandler(action, ticker_command(action)))
    for action in GLOBAL_ACTIONS:
        app.add_handler(CommandHandler(action, global_command(action)))
    app.add_handler(CommandHandler("compare", compare_command))
    app.add_handler(CommandHandler("vs", compare_command))
    app.add_handler(CommandHandler("overview", compare_command))
    app.add_handler(CommandHandler("watch", watch))
    app.add_handler(CommandHandler("unwatch", unwatch))
    app.add_handler(CommandHandler("watchlist", watchlist))
    app.add_handler(CommandHandler("hold", hold))
    app.add_handler(CommandHandler("portfolio", portfolio_command))
    app.add_handler(CommandHandler("export", export_command))
    app.add_handler(CommandHandler("subscribe", subscribe))
    app.add_handler(CommandHandler("unsubscribe", unsubscribe))
    app.add_handler(CommandHandler("alert", alert))
    app.add_handler(CommandHandler("alerts", alerts))
    app.add_handler(CommandHandler("delalert", delalert))
    app.add_handler(CallbackQueryHandler(on_callback))
    app.add_error_handler(on_error)
    return app


def main():
    build_app().run_polling()


if __name__ == "__main__":
    main()
