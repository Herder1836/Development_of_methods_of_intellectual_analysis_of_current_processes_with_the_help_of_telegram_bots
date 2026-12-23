"""
Дані користувачів бота й міні-застосунку (лише робота з БД; відправка повідомлень --
у notifier.py): підписка на щоденний огляд, сповіщення (ціна / зміна у % / RSI),
мова інтерфейсу, список активів і портфель.
"""

import sqlite3

from config import DB_PATH
from database import utc_now_iso


def _connect():
    return sqlite3.connect(DB_PATH)


# ---------------------------------------------------------------------
# Щоденний огляд
# ---------------------------------------------------------------------

def add_subscriber(chat_id: int) -> bool:
    """Підписує чат. Повертає True, якщо підписка нова."""
    conn = _connect()
    cur = conn.execute("INSERT OR IGNORE INTO subscribers (chat_id, created_at) VALUES (?, ?)",
                       (chat_id, utc_now_iso()))
    conn.commit()
    added = cur.rowcount > 0
    conn.close()
    return added


def remove_subscriber(chat_id: int) -> bool:
    conn = _connect()
    cur = conn.execute("DELETE FROM subscribers WHERE chat_id = ?", (chat_id,))
    conn.commit()
    removed = cur.rowcount > 0
    conn.close()
    return removed


def is_subscribed(chat_id: int) -> bool:
    conn = _connect()
    row = conn.execute("SELECT 1 FROM subscribers WHERE chat_id = ?", (chat_id,)).fetchone()
    conn.close()
    return row is not None


def subscribers_due(today: str) -> list:
    """Чати, яким сьогодні (дата UTC) огляд ще не надсилався."""
    conn = _connect()
    rows = conn.execute("SELECT chat_id FROM subscribers WHERE last_digest IS NULL OR last_digest != ?",
                        (today,)).fetchall()
    conn.close()
    return [r[0] for r in rows]


def mark_digest_sent(chat_id: int, today: str):
    conn = _connect()
    conn.execute("UPDATE subscribers SET last_digest = ? WHERE chat_id = ?", (today, chat_id))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------
# Цінові сповіщення
# ---------------------------------------------------------------------

def count_active_alerts(chat_id: int) -> int:
    conn = _connect()
    n = conn.execute("SELECT COUNT(*) FROM alerts WHERE chat_id = ? AND triggered_at IS NULL",
                     (chat_id,)).fetchone()[0]
    conn.close()
    return n


def add_alert(chat_id: int, ticker: str, direction: str, target: float,
              metric: str = "price", window: int = 1) -> int:
    """
    metric: 'price' (ціна), 'change' (зміна ціни у % за window днів) або 'rsi'.
    direction: 'above' (показник >= target) або 'below' (<= target).
    """
    conn = _connect()
    cur = conn.execute(
        "INSERT INTO alerts (chat_id, ticker, direction, target, created_at, metric, window) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (chat_id, ticker, direction, target, utc_now_iso(), metric, window))
    conn.commit()
    alert_id = cur.lastrowid
    conn.close()
    return alert_id


def list_alerts(chat_id: int) -> list:
    """Активні сповіщення чату: [(id, ticker, metric, direction, target, window)]."""
    conn = _connect()
    rows = conn.execute(
        "SELECT id, ticker, metric, direction, target, window FROM alerts "
        "WHERE chat_id = ? AND triggered_at IS NULL ORDER BY id", (chat_id,)).fetchall()
    conn.close()
    return rows


def delete_alert(chat_id: int, alert_id: int) -> bool:
    """Видаляє сповіщення, лише якщо воно належить цьому чату."""
    conn = _connect()
    cur = conn.execute("DELETE FROM alerts WHERE id = ? AND chat_id = ?", (alert_id, chat_id))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


def active_alerts() -> list:
    """Усі активні сповіщення: [(id, chat_id, ticker, metric, direction, target, window)]."""
    conn = _connect()
    rows = conn.execute("SELECT id, chat_id, ticker, metric, direction, target, window FROM alerts "
                        "WHERE triggered_at IS NULL").fetchall()
    conn.close()
    return rows


def mark_triggered(alert_id: int):
    conn = _connect()
    conn.execute("UPDATE alerts SET triggered_at = ? WHERE id = ?", (utc_now_iso(), alert_id))
    conn.commit()
    conn.close()


def remove_chat(chat_id: int):
    """Видаляє всі підписки чату (наприклад, якщо користувач заблокував бота)."""
    conn = _connect()
    conn.execute("DELETE FROM subscribers WHERE chat_id = ?", (chat_id,))
    conn.execute("DELETE FROM alerts WHERE chat_id = ? AND triggered_at IS NULL", (chat_id,))
    conn.execute("DELETE FROM watchlist WHERE chat_id = ?", (chat_id,))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------
# Мова інтерфейсу
# ---------------------------------------------------------------------

def get_lang(chat_id: int):
    """Збережена мова чату ('uk' / 'en') або None, якщо ще не обрано."""
    conn = _connect()
    row = conn.execute("SELECT lang FROM chat_settings WHERE chat_id = ?", (chat_id,)).fetchone()
    conn.close()
    return row[0] if row else None


def set_lang(chat_id: int, lang: str):
    conn = _connect()
    conn.execute("INSERT INTO chat_settings (chat_id, lang) VALUES (?, ?) "
                 "ON CONFLICT (chat_id) DO UPDATE SET lang = excluded.lang", (chat_id, lang))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------
# Список активів
# ---------------------------------------------------------------------

def list_watch(chat_id: int) -> list:
    conn = _connect()
    rows = conn.execute("SELECT ticker FROM watchlist WHERE chat_id = ? ORDER BY rowid", (chat_id,)).fetchall()
    conn.close()
    return [r[0] for r in rows]


def add_watch(chat_id: int, ticker: str) -> bool:
    conn = _connect()
    cur = conn.execute("INSERT OR IGNORE INTO watchlist (chat_id, ticker) VALUES (?, ?)", (chat_id, ticker))
    conn.commit()
    added = cur.rowcount > 0
    conn.close()
    return added


def remove_watch(chat_id: int, ticker: str) -> bool:
    conn = _connect()
    cur = conn.execute("DELETE FROM watchlist WHERE chat_id = ? AND ticker = ?", (chat_id, ticker))
    conn.commit()
    removed = cur.rowcount > 0
    conn.close()
    return removed


# ---------------------------------------------------------------------
# Портфель
# ---------------------------------------------------------------------

def set_holding(chat_id: int, ticker: str, amount: float, cost=None):
    """Задає кількість активу в портфелі (amount <= 0 видаляє позицію)."""
    conn = _connect()
    if amount <= 0:
        conn.execute("DELETE FROM holdings WHERE chat_id = ? AND ticker = ?", (chat_id, ticker))
    else:
        conn.execute(
            "INSERT INTO holdings (chat_id, ticker, amount, cost, updated_at) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT (chat_id, ticker) DO UPDATE SET amount = excluded.amount, "
            "cost = COALESCE(excluded.cost, cost), updated_at = excluded.updated_at",
            (chat_id, ticker, amount, cost, utc_now_iso()))
    conn.commit()
    conn.close()


def list_holdings(chat_id: int) -> list:
    """Позиції портфеля: [(ticker, amount, cost)] у порядку додавання."""
    conn = _connect()
    rows = conn.execute("SELECT ticker, amount, cost FROM holdings WHERE chat_id = ? ORDER BY rowid",
                        (chat_id,)).fetchall()
    conn.close()
    return rows
