"""
Робота з базою даних SQLite.

Усі часові мітки зберігаються в UTC у форматі 'YYYY-MM-DDTHH:MM:SS'
(без часового поясу й мікросекунд), тому поведінка не залежить від
налаштувань годинника сервера, на якому запущено проект.
"""

import sqlite3
from datetime import date, datetime, timedelta, timezone

from config import DB_PATH


def utc_now_iso() -> str:
    """Поточний момент у UTC, ISO-рядок з точністю до секунди."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def init_db():
    """Створює таблицю для зберігання курсів, якщо її ще немає."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS rates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_type TEXT,       -- 'crypto' або 'currency'
            ticker TEXT,           -- BTC, ETH, USD, EUR ...
            price REAL,
            timestamp TEXT,        -- UTC, 'YYYY-MM-DDTHH:MM:SS'
            UNIQUE (ticker, timestamp)  -- захист від дублікатів при повторному запуску
        )
    """)
    conn.commit()
    conn.close()


def save_rate(asset_type: str, ticker: str, price: float):
    """Зберігає один запис курсу в БД (з поточним часом UTC)."""
    save_rate_with_timestamp(asset_type, ticker, price, utc_now_iso())


def save_rate_with_timestamp(asset_type: str, ticker: str, price: float, timestamp: str):
    """Зберігає запис курсу із заданою часовою міткою (для історичних даних)."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT OR IGNORE INTO rates (asset_type, ticker, price, timestamp) "
        "VALUES (?, ?, ?, ?)",
        (asset_type, ticker, price, timestamp)
    )
    conn.commit()
    conn.close()


def save_many(asset_type: str, ticker: str, points: list):
    """Зберігає список (timestamp, price) одним підключенням і однією транзакцією."""
    conn = sqlite3.connect(DB_PATH)
    conn.executemany(
        "INSERT OR IGNORE INTO rates (asset_type, ticker, price, timestamp) "
        "VALUES (?, ?, ?, ?)",
        [(asset_type, ticker, price, ts) for ts, price in points]
    )
    conn.commit()
    conn.close()


def get_history(ticker: str, limit: int = 1000):
    """
    Повертає останні N записів курсу за тікером у хронологічному порядку
    (від старих до нових) як список кортежів (price, timestamp).
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT price, timestamp FROM rates WHERE ticker = ? "
        "ORDER BY timestamp DESC LIMIT ?",
        (ticker, limit)
    )
    rows = cur.fetchall()
    conn.close()
    rows.reverse()
    return rows


def get_daily_series(ticker: str, fill_gaps: bool = True):
    """
    Повертає денний ряд курсу: для кожної календарної дати -- ОСТАННЄ значення
    за день. Це приводить крипту (точки щогодини) і валюти НБУ (раз на добу)
    до однакової частоти, тому методи й активи можна порівнювати чесно.

    fill_gaps=True: дні без записів (вихідні й свята в НБУ) заповнюються
    останнім відомим значенням. Це відповідає реальності -- офіційний курс
    діє до публікації наступного, -- і робить ряд безперервним: "7 днів" це
    справді 7 календарних днів, а дати прогнозу йдуть підряд.

    Повертає два списки: dates (рядки 'YYYY-MM-DD') і prices (float).
    """
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT price, timestamp FROM rates WHERE ticker = ? ORDER BY timestamp ASC",
        (ticker,)
    )
    rows = cur.fetchall()
    conn.close()

    by_day = {}
    for price, ts in rows:
        by_day[ts[:10]] = price   # пізніший запис дня перезаписує ранній
    if not by_day:
        return [], []

    observed = sorted(by_day)
    if not fill_gaps:
        return observed, [by_day[d] for d in observed]

    day = date.fromisoformat(observed[0])
    last = date.fromisoformat(observed[-1])
    dates, prices, current = [], [], by_day[observed[0]]
    while day <= last:
        key = day.isoformat()
        current = by_day.get(key, current)
        dates.append(key)
        prices.append(current)
        day += timedelta(days=1)
    return dates, prices
