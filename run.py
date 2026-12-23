"""
Єдиний запуск усієї системи:

  1) створює БД і довантажує історію, якщо її замало (першого запуску,
     нових активів або збільшеної HISTORY_DAYS);
  2) у фоні кожні COLLECT_INTERVAL_MIN хвилин оновлює курси і веде
     журнал прогнозів;
  3) у фоні піднімає веб-сервер (API + міні-застосунок) на PORT;
  4) запускає телеграм-бота.

Запуск:  python run.py
"""

import threading
import time

import journal
import notifier
import validation
from analysis import analyze
from api import run_api
from bot import build_app
from collector import backfill_history, collect_data_once
from config import ALL_TICKERS, COLLECT_INTERVAL_MIN, HISTORY_DAYS, PORT, WEBAPP_URL
from database import get_daily_series, init_db


def needs_backfill() -> bool:
    """True, якщо в когось із активів історія коротша за ~90 % від HISTORY_DAYS."""
    return any(len(get_daily_series(t)[1]) < HISTORY_DAYS * 0.9 for t in ALL_TICKERS)


def _journal_step():
    try:
        print(f"[ЖУРНАЛ] {journal.run_daily()}")
    except Exception as e:  # noqa: BLE001 -- журнал не повинен зупиняти систему
        print(f"[ПОМИЛКА] журнал прогнозів: {e}")


def _notify_step():
    try:
        done = notifier.run_notifications()
        if any(done.values()):
            print(f"[СПОВІЩЕННЯ] {done}")
    except Exception as e:  # noqa: BLE001 -- сповіщення не повинні зупиняти збір даних
        print(f"[ПОМИЛКА] сповіщення: {e}")


def warm_up():
    """
    Фоново «прогріває» кеші (аналіз і валідацію всіх активів), щоб перше відкриття
    міні-застосунку не чекало на важкі обчислення моделей.
    """
    for ticker in ALL_TICKERS:
        try:
            analyze(ticker)
            validation.validate(ticker)
        except Exception as e:  # noqa: BLE001 -- прогрів не повинен зупиняти систему
            print(f"[ПРОГРІВ] {ticker}: {e}")
    print("[ПРОГРІВ] кеші готові")


def collector_loop():
    """Фонове оновлення курсів. Помилки мережі не зупиняють цикл."""
    while True:
        time.sleep(COLLECT_INTERVAL_MIN * 60)
        try:
            collect_data_once()
        except Exception as e:  # noqa: BLE001 -- цикл має жити, що б не сталося
            print(f"[ПОМИЛКА] фоновий збір: {e}")
        _journal_step()
        _notify_step()


def main():
    init_db()
    if needs_backfill():
        print("Історії замало -- довантажую...")
        backfill_history()
    collect_data_once()
    _journal_step()
    _notify_step()

    threading.Thread(target=collector_loop, daemon=True).start()
    threading.Thread(target=run_api, daemon=True).start()
    threading.Thread(target=warm_up, daemon=True).start()
    print(f"Веб-сервер: http://localhost:{PORT}")
    print(f"Міні-застосунок у Telegram: {WEBAPP_URL or 'НЕ НАЛАШТОВАНО (задайте WEBAPP_URL)'}")

    build_app().run_polling()


if __name__ == "__main__":
    main()
