"""
Конфігурація проекту: шляхи, перелік активів, параметри запитів і аналізу.

Усі "налаштування" зібрані тут, щоб їх можна було змінювати в одному місці,
не чіпаючи решту коду. Секрети (BOT_TOKEN) беруться ЛИШЕ зі змінних
оточення або з файлу .env (див. .env) -- у коді їх немає.
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Необов'язково: підхоплює змінні з файлу .env, якщо встановлено python-dotenv
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

# --- Шляхи -------------------------------------------------------------
DB_PATH = Path(os.getenv("DB_PATH", BASE_DIR / "rates.db"))
CHARTS_DIR = BASE_DIR / "charts"
WEBAPP_DIR = BASE_DIR / "webapp"

# --- Активи ------------------------------------------------------------
# Криптовалюти: ідентифікатор у CoinGecko
CRYPTO_ASSETS = {"bitcoin": "BTC", "ethereum": "ETH"}
# Валюти (офіційний курс НБУ)
CURRENCY_ASSETS = ["USD", "EUR"]
# Усі тікери, з якими працює система
ALL_TICKERS = list(CRYPTO_ASSETS.values()) + CURRENCY_ASSETS

# --- Параметри даних та аналізу ---------------------------------------
HISTORY_DAYS = 60      # за скільки днів завантажувати історію
MIN_TRAIN_DAYS = 40    # мінімум днів історії для навчання методу
N_ORIGINS = 3          # скільки "точок прогнозу" в walk-forward перевірці (днів)
FORECAST_DAYS = 7      # на скільки днів уперед будується прогноз
TEST_STEPS = 7         # довжина відкладеного відрізка для ілюстрації на графіку
COLLECT_INTERVAL_MIN = 30  # як часто фоново оновлювати курси (хв)
ANALYSIS_CACHE_SEC = 300   # скільки секунд API тримає готовий аналіз у кеші

# Параметри методів прогнозу
SMA_FORECAST_WINDOW = 5    # вікно ковзного середнього в методі 2
STRUCT_MAX_DEGREE = 5      # макс. ступінь полінома в структурній ідентифікації
STRUCT_TRAIN_PART = 0.6    # частка вибірки для навчання (решта -- контрольна)

# --- HTTP --------------------------------------------------------------
# Деякі сервери блокують запити без User-Agent.
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}
HTTP_RETRIES = 3           # скільки спроб на один запит
HTTP_BACKOFF_SEC = 5       # базова пауза між спробами (росте вдвічі)

# --- Telegram ----------------------------------------------------------
# оточення BOT_TOKEN (на хостингу -- у налаштуваннях сервісу).
BOT_TOKEN = os.getenv("BOT_TOKEN", "")

# URL міні-застосунку (HTTPS). Порожній -- кнопка міні-застосунку вимкнена.
WEBAPP_URL = os.getenv("WEBAPP_URL", "")
# Порт локального веб-сервера (API + сторінка міні-застосунку).
PORT = int(os.getenv("PORT", "8000"))

# Людські назви активів для інтерфейсу
ASSET_NAMES = {
    "BTC": ("Bitcoin", "crypto"),
    "ETH": ("Ethereum", "crypto"),
    "USD": ("Долар США", "currency"),
    "EUR": ("Євро", "currency"),
}
