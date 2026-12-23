"""
Робота з базою даних SQLite.

Усі часові мітки зберігаються в UTC у форматі 'YYYY-MM-DDTHH:MM:SS'
(без часового поясу й мікросекунд), тому поведінка не залежить від
налаштувань годинника сервера, на якому запущено проект.

Таблиці:
  rates         -- курси: ціна, а для криптовалют ще капіталізація й обсяг;
  forecast_log  -- журнал прогнозів (див. journal.py).
"""

import sqlite3
from datetime import date, datetime, timedelta, timezone

from config import DB_PATH

# Характеристики, за якими можна будувати денні ряди (захист від SQL-ін'єкцій:
# назва колонки підставляється в запит лише з цього списку)
FIELDS = ("price", "market_cap", "volume")


def utc_now_iso() -> str:
    """Поточний момент у UTC, ISO-рядок з точністю до секунди."""
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")


def init_db():
    """Створює таблиці, якщо їх ще немає, і доповнює стару таблицю rates."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS rates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asset_type TEXT,       -- 'crypto' або 'currency'
            ticker TEXT,           -- BTC, ETH, USD, EUR ...
            price REAL,
            timestamp TEXT,        -- UTC, 'YYYY-MM-DDTHH:MM:SS'
            market_cap REAL,       -- ринкова капіталізація, USD (лише крипта)
            volume REAL,           -- обсяг торгів за 24 год, USD (лише крипта)
            UNIQUE (ticker, timestamp)  -- захист від дублікатів при повторному запуску
        )
    """)
    # міграція БД, створеної попередньою версією (без капіталізації й обсягу)
    columns = {row[1] for row in cur.execute("PRAGMA table_info(rates)")}
    for column in ("market_cap", "volume"):
        if column not in columns:
            cur.execute(f"ALTER TABLE rates ADD COLUMN {column} REAL")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS forecast_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            method TEXT NOT NULL,
            origin_date TEXT NOT NULL,   -- дата останнього відомого значення
            target_date TEXT NOT NULL,   -- дата, на яку зроблено прогноз
            horizon INTEGER NOT NULL,    -- target_date - origin_date, днів
            predicted REAL NOT NULL,
            actual REAL,                 -- заповнюється, коли факт стає відомим
            UNIQUE (ticker, method, origin_date, target_date)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS subscribers (
            chat_id INTEGER PRIMARY KEY,     -- чат, що підписався на щоденний огляд
            created_at TEXT NOT NULL,
            last_digest TEXT                 -- дата (UTC) останньої відправки огляду
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            direction TEXT NOT NULL,         -- 'above' (вище цілі) або 'below' (нижче)
            target REAL NOT NULL,
            created_at TEXT NOT NULL,
            triggered_at TEXT                -- заповнюється, коли сповіщення спрацювало
        )
    """)
    # міграція сповіщень: тип показника (ціна / зміна у % / RSI) і вікно в днях
    alert_columns = {row[1] for row in cur.execute("PRAGMA table_info(alerts)")}
    if "metric" not in alert_columns:
        cur.execute("ALTER TABLE alerts ADD COLUMN metric TEXT NOT NULL DEFAULT 'price'")
    if "window" not in alert_columns:
        cur.execute("ALTER TABLE alerts ADD COLUMN window INTEGER NOT NULL DEFAULT 1")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_settings (
            chat_id INTEGER PRIMARY KEY,
            lang TEXT                          -- 'uk' або 'en'
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS holdings (
            chat_id INTEGER NOT NULL,          -- id чату (у приватному чаті збігається з id користувача)
            ticker TEXT NOT NULL,
            amount REAL NOT NULL,              -- кількість одиниць активу
            cost REAL,                         -- середня ціна купівлі в валюті котирування (необов'язково)
            updated_at TEXT NOT NULL,
            PRIMARY KEY (chat_id, ticker)
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS watchlist (
            chat_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            PRIMARY KEY (chat_id, ticker)
        )
    """)
    conn.commit()
    conn.close()


_UPSERT = (
    "INSERT INTO rates (asset_type, ticker, price, timestamp, market_cap, volume) "
    "VALUES (?, ?, ?, ?, ?, ?) "
    "ON CONFLICT (ticker, timestamp) DO UPDATE SET "
    "market_cap = COALESCE(excluded.market_cap, market_cap), "
    "volume = COALESCE(excluded.volume, volume)"
)
# Ціна наявного запису не змінюється; лише доповнюються капіталізація й обсяг.


def save_rate(asset_type: str, ticker: str, price: float,
              market_cap: float = None, volume: float = None):
    """Зберігає один запис курсу в БД (з поточним часом UTC)."""
    save_rate_with_timestamp(asset_type, ticker, price, utc_now_iso(), market_cap, volume)


def save_rate_with_timestamp(asset_type: str, ticker: str, price: float, timestamp: str,
                             market_cap: float = None, volume: float = None):
    """Зберігає запис курсу із заданою часовою міткою (для історичних даних)."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(_UPSERT, (asset_type, ticker, price, timestamp, market_cap, volume))
    conn.commit()
    conn.close()


def save_many(asset_type: str, ticker: str, points: list):
    """
    Зберігає список точок одним підключенням і однією транзакцією.
    Точка: (timestamp, price) або (timestamp, price, market_cap, volume).
    """
    rows = []
    for point in points:
        ts, price = point[0], point[1]
        cap = point[2] if len(point) > 2 else None
        vol = point[3] if len(point) > 3 else None
        rows.append((asset_type, ticker, price, ts, cap, vol))
    conn = sqlite3.connect(DB_PATH)
    conn.executemany(_UPSERT, rows)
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


def get_daily_series(ticker: str, fill_gaps: bool = True, field: str = "price"):
    """
    Повертає денний ряд: для кожної календарної дати -- ОСТАННЄ значення
    за день. Це приводить крипту (точки щогодини) і валюти НБУ (раз на добу)
    до однакової частоти, тому методи й активи можна порівнювати чесно.

    field: 'price' (за замовчуванням), 'market_cap' або 'volume'. Для двох
    останніх беруться лише записи, де значення відоме (валюти їх не мають).

    fill_gaps=True: дні без записів (вихідні й свята в НБУ) заповнюються
    останнім відомим значенням. Це відповідає реальності -- офіційний курс
    діє до публікації наступного, -- і робить ряд безперервним: "7 днів" це
    справді 7 календарних днів, а дати прогнозу йдуть підряд.

    Повертає два списки: dates (рядки 'YYYY-MM-DD') і values (float).
    """
    if field not in FIELDS:
        raise ValueError(f"Невідома характеристика: {field}")
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        f"SELECT {field}, timestamp FROM rates "
        f"WHERE ticker = ? AND {field} IS NOT NULL ORDER BY timestamp ASC",
        (ticker,)
    )
    rows = cur.fetchall()
    conn.close()

    by_day = {}
    for value, ts in rows:
        by_day[ts[:10]] = value   # пізніший запис дня перезаписує ранній
    if not by_day:
        return [], []

    observed = sorted(by_day)
    if not fill_gaps:
        return observed, [by_day[d] for d in observed]

    day = date.fromisoformat(observed[0])
    last = date.fromisoformat(observed[-1])
    dates, values, current = [], [], by_day[observed[0]]
    while day <= last:
        key = day.isoformat()
        current = by_day.get(key, current)
        dates.append(key)
        values.append(current)
        day += timedelta(days=1)
    return dates, values
