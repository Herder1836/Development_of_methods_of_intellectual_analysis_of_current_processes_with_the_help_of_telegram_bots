"""
Журнал прогнозів: чесна перевірка «вперед», а не лише на історії.

Щодня для кожного активу й кожного методу зберігається прогноз на
FORECAST_DAYS днів уперед. Коли настає цільова дата й відома фактична
ціна, до запису додається факт, і по накопичених парах «прогноз -- факт»
рахується реальна похибка кожного методу для горизонтів 1 і 7 днів
(ідея завдання 6.3 посібника: зафіксувати дані, зачекати, порівняти).
"""

import sqlite3
from datetime import date, datetime, timedelta, timezone

import numpy as np

from config import ALL_TICKERS, DB_PATH, FORECAST_DAYS, MIN_TRAIN_DAYS, TRAIN_DEPTH
from database import get_daily_series
from forecasting import BASELINE_METHOD, METHODS, forecast_cached


def _today_utc() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def log_forecasts(tickers=None) -> int:
    """
    Зберігає поточні прогнози всіх методів. Для пари (актив, метод, дата
    останнього відомого значення) запис створюється один раз, тож функцію
    безпечно викликати часто. Повертає кількість доданих рядків.
    """
    rows = []
    for ticker in (tickers or ALL_TICKERS):
        dates, values = get_daily_series(ticker)
        if len(values) < MIN_TRAIN_DAYS:
            continue
        window = np.array(values[-TRAIN_DEPTH:], dtype=float)
        origin = date.fromisoformat(dates[-1])
        for name, forecast in forecast_cached(window, FORECAST_DAYS).items():
            for h in range(1, FORECAST_DAYS + 1):
                rows.append((ticker, name, origin.isoformat(),
                             (origin + timedelta(days=h)).isoformat(), h, float(forecast[h - 1])))
    conn = sqlite3.connect(DB_PATH)
    before = conn.total_changes
    conn.executemany(
        "INSERT OR IGNORE INTO forecast_log "
        "(ticker, method, origin_date, target_date, horizon, predicted) VALUES (?, ?, ?, ?, ?, ?)",
        rows)
    conn.commit()
    added = conn.total_changes - before
    conn.close()
    return added


def update_actuals() -> int:
    """
    Підставляє факт у записи, чия цільова дата вже минула. Поточна доба
    (UTC) ще не завершена, тому факт для неї не береться.
    Повертає кількість оновлених рядків.
    """
    conn = sqlite3.connect(DB_PATH)
    pending = conn.execute(
        "SELECT DISTINCT ticker FROM forecast_log WHERE actual IS NULL AND target_date < ?",
        (_today_utc(),)).fetchall()
    updated = 0
    for (ticker,) in pending:
        dates, values = get_daily_series(ticker)
        actual_by_day = dict(zip(dates, values))
        rows = conn.execute(
            "SELECT id, target_date FROM forecast_log "
            "WHERE ticker = ? AND actual IS NULL AND target_date < ?",
            (ticker, _today_utc())).fetchall()
        for row_id, target in rows:
            if target in actual_by_day:
                conn.execute("UPDATE forecast_log SET actual = ? WHERE id = ?",
                             (actual_by_day[target], row_id))
                updated += 1
    conn.commit()
    conn.close()
    return updated


def run_daily() -> dict:
    """Один цикл ведення журналу: додати нові прогнози й підтягнути факти."""
    return {"added": log_forecasts(), "updated": update_actuals()}


def summary(ticker: str, horizons=(1, FORECAST_DAYS)) -> dict:
    """
    Реальна похибка методів за журналом: для кожного горизонту -- MAPE і
    кількість перевірених прогнозів, а також відношення до наївного еталона.
    """
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT method, horizon, predicted, actual FROM forecast_log "
        "WHERE ticker = ? AND actual IS NOT NULL AND horizon IN (%s)" % ",".join("?" * len(horizons)),
        (ticker, *horizons)).fetchall()
    first = conn.execute("SELECT MIN(origin_date), COUNT(DISTINCT origin_date) FROM forecast_log WHERE ticker = ?",
                         (ticker,)).fetchone()
    conn.close()

    table = {}
    for method, horizon, predicted, actual in rows:
        table.setdefault((method, horizon), []).append(abs(predicted - actual) / actual * 100)
    result = []
    for method in METHODS:
        item = {"method": method, "horizons": {}}
        for h in horizons:
            errors = table.get((method, h), [])
            baseline = table.get((BASELINE_METHOD, h), [])
            if errors:
                mape_value = float(np.mean(errors))
                base_value = float(np.mean(baseline)) if baseline else None
                item["horizons"][str(h)] = {
                    "mape": round(mape_value, 3), "n": len(errors),
                    "vs_naive": round(mape_value / base_value, 3) if base_value else None}
        result.append(item)
    return {"ticker": ticker, "since": first[0], "origins": first[1],
            "horizons": list(horizons), "methods": result,
            "verified": max((len(v) for v in table.values()), default=0)}
