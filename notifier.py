"""
Фонові сповіщення бота: щоденний огляд ринку та цінові алерти.

Повідомлення надсилаються прямим запитом до Bot API (requests), а не через
бібліотеку бота, тому функції можна викликати з фонового потоку збору даних
(див. run.py), не чіпаючи цикл подій Telegram-бота.
"""

import numpy as np
import requests

import bot_content
import subscriptions
from config import ALL_TICKERS, BOT_TOKEN, DIGEST_HOUR_UTC, HTTP_HEADERS
from database import get_daily_series, utc_now_iso
from i18n import DEFAULT_LANG
from indicators import calc_rsi

API_URL = "https://api.telegram.org/bot{token}/sendMessage"


def send_telegram(chat_id: int, text: str, parse_mode: str = "HTML") -> bool:
    """
    Надсилає повідомлення. Якщо чат більше недоступний (користувач заблокував
    бота або видалив чат), його підписки видаляються.
    """
    if not BOT_TOKEN:
        return False
    try:
        response = requests.post(
            API_URL.format(token=BOT_TOKEN), headers=HTTP_HEADERS, timeout=15,
            json={"chat_id": chat_id, "text": text, "parse_mode": parse_mode,
                  "disable_web_page_preview": True})
    except requests.RequestException as e:
        print(f"[ПОМИЛКА] сповіщення чату {chat_id}: {e}")
        return False
    if response.status_code == 403 or (response.status_code == 400 and "chat not found" in response.text):
        subscriptions.remove_chat(chat_id)
        return False
    return response.ok


def metric_value(ticker: str, metric: str, window: int = 1):
    """Поточне значення показника для сповіщення: ціна, зміна у % за window днів або RSI."""
    _, values = get_daily_series(ticker)
    if not values:
        return None
    prices = np.array(values, dtype=float)
    if metric == "price":
        return float(prices[-1])
    if metric == "change":
        return float((prices[-1] / prices[-1 - window] - 1) * 100) if len(prices) > window else None
    if metric == "rsi":
        return float(calc_rsi(prices))
    return None


def check_alerts() -> int:
    """Перевіряє активні сповіщення (ціна, зміна у %, RSI); повертає кількість спрацьованих."""
    fired = 0
    for alert_id, chat_id, ticker, metric, direction, target, window in subscriptions.active_alerts():
        if ticker not in ALL_TICKERS:
            continue
        value = metric_value(ticker, metric, window)
        if value is None:
            continue
        reached = value >= target if direction == "above" else value <= target
        if not reached:
            continue
        lang = subscriptions.get_lang(chat_id) or DEFAULT_LANG
        subscriptions.mark_triggered(alert_id)
        send_telegram(chat_id, bot_content.alert_message(ticker, metric, direction, target, value, window, lang))
        fired += 1
    return fired


def send_daily_digest() -> int:
    """
    Надсилає огляд ринку підписникам, яким він сьогодні ще не надходив, але
    не раніше за DIGEST_HOUR_UTC. Повертає кількість надісланих повідомлень.
    """
    now = utc_now_iso()
    today, hour = now[:10], int(now[11:13])
    if hour < DIGEST_HOUR_UTC:
        return 0
    due = subscriptions.subscribers_due(today)
    if not due:
        return 0
    texts = {}                       # (мова, список активів) -> готовий текст
    sent = 0
    for chat_id in due:
        lang = subscriptions.get_lang(chat_id) or DEFAULT_LANG
        tickers = tuple(subscriptions.list_watch(chat_id))
        key = (lang, tickers)
        if key not in texts:
            try:
                texts[key] = bot_content.digest_text(lang, list(tickers) or None)
            except bot_content.UserError:
                texts[key] = None     # даних ще немає -- спробуємо наступного циклу
        if texts[key] and send_telegram(chat_id, texts[key]):
            subscriptions.mark_digest_sent(chat_id, today)
            sent += 1
    return sent


def run_notifications() -> dict:
    return {"alerts": check_alerts(), "digests": send_daily_digest()}
