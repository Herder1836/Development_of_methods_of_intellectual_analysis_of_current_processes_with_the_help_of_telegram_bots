"""
Двомовність (українська / англійська) для бота та API.

Тексти пишуться парою «українська / англійська» поруч у місці використання:

    _ = tr(lang)
    _("Курс", "Rate")

Тож вихідною мовою лишається українська, а англійський варіант завжди видно
поруч і його легко не забути. Ідентифікатори методів (ключі METHODS) --
українські рядки, тому для показу вони перекладаються словником METHOD_EN.
"""

import re

LANGS = ("uk", "en")
DEFAULT_LANG = "uk"


def normalize_lang(code) -> str:
    """Код мови Telegram (uk, ru, en-US, ...) -> 'uk' або 'en'. Українська, російська й білоруська -> 'uk'."""
    if not code:
        return DEFAULT_LANG
    return "uk" if str(code).lower()[:2] in ("uk", "ru", "be") else "en"


def tr(lang: str):
    """Повертає функцію _(uk, en), що вибирає текст за мовою."""
    english = (lang == "en")
    return lambda uk, en: en if english else uk


METHOD_EN = {
    "Поліноміальна апроксимація": "Polynomial fit",
    "Ковзне середнє (SMA-5)": "Moving average (SMA-5)",
    "Лінійна регресія": "Linear regression",
    "Наївний (останнє значення)": "Naive (last value)",
    "Метод Хольта": "Holt's method",
    "Структурна ідентифікація з ФНЧ": "Structural identification with LPF",
    "ETS (загасаючий тренд)": "ETS (damped trend)",
    "ARIMA(1,1,1)": "ARIMA(1,1,1)",
    "Ансамбль (медіана всіх)": "Ensemble (median of all)",
    "Ансамбль (стійкі методи)": "Ensemble (stable methods)",
}
SHORT_EN = {
    "Поліноміальна апроксимація": "Polynomial", "Ковзне середнє (SMA-5)": "SMA-5",
    "Лінійна регресія": "Lin. regr.", "Наївний (останнє значення)": "Naive",
    "Метод Хольта": "Holt", "Структурна ідентифікація з ФНЧ": "LPF-struct.",
    "ETS (загасаючий тренд)": "ETS", "ARIMA(1,1,1)": "ARIMA",
    "Ансамбль (медіана всіх)": "Ens. median", "Ансамбль (стійкі методи)": "Ens. stable",
}
ASSET_EN = {"USD": "US Dollar", "EUR": "Euro"}


def method_name(name: str, lang: str) -> str:
    return METHOD_EN.get(name, name) if lang == "en" else name


def short_method_name(name: str, lang: str) -> str:
    from forecasting import SHORT_NAMES
    return SHORT_EN.get(name, name) if lang == "en" else SHORT_NAMES.get(name, name)


def asset_name(ticker: str, uk_name: str, lang: str) -> str:
    return ASSET_EN.get(ticker, uk_name) if lang == "en" else uk_name


def rsi_state(value: float) -> str:
    """Код стану RSI: overbought / oversold / neutral (мовою інтерфейсу текст формує клієнт)."""
    return "overbought" if value >= 70 else "oversold" if value <= 30 else "neutral"


# Переклад повідомлень про помилки, що піднімають аналітичні модулі (вони пишуться
# українською). Невідоме повідомлення повертається без змін.
_ERROR_PATTERNS = [
    (r"Потрібна бібліотека scikit-learn.*", "The scikit-learn library is required: pip install scikit-learn"),
    (r"Замало даних для класифікації: є (\d+) прикладів, потрібно (\d+)",
     r"Not enough data for classification: \1 examples, need \2"),
    (r"У навчальній вибірці лише один клас.*", "Only one class in the training set - classification is impossible"),
    (r"Для кластеризації потрібен BTC.*", "BTC is required as the reference asset for clustering"),
    (r"k має бути від 2 до (\d+)", r"k must be between 2 and \1"),
    (r"k має бути цілим числом", "k must be an integer"),
    (r"Недостатньо активів з даними для кореляції", "Not enough assets with data for correlation"),
    (r"Спільних днів замало для розрахунку кореляції", "Too few common days to compute correlation"),
    (r"Є нульові або від'ємні значення.*", "Zero or negative values present - returns are undefined"),
    (r"Невідома характеристика: (.*)", r"Unknown characteristic: \1"),
    (r"Невідомий режим: (.*)", r"Unknown mode: \1"),
    (r"Замало даних для автокореляційної функції", "Not enough data for the autocorrelation function"),
    (r"Ряд сталий.*", "The series is constant - autocorrelation is undefined"),
    (r"Спектральний аналіз доступний лише для криптовалют.*",
     "Spectral analysis is available for cryptocurrencies only (NBU currencies have no weekend data)"),
    (r"Для спектра потрібно щонайменше (\d+) днів історії", r"The spectrum needs at least \1 days of history"),
    (r"Горизонт не може перевищувати (\d+) днів", r"The horizon cannot exceed \1 days"),
    (r"Для валідації замало даних: є (\d+) днів, потрібно щонайменше (\d+)",
     r"Not enough data for validation: \1 days, need at least \2"),
    (r"Оберіть два різні активи", "Choose two different assets"),
    (r"Для порівняння замало спільних днів", "Too few common days for the comparison"),
    (r"Портфель порожній", "The portfolio is empty"),
    (r"Немає даних для активу (.*)", r"No data for asset \1"),
    (r"Недостатньо спільних днів для оцінки портфеля", "Too few common days to value the portfolio"),
    (r"Для оцінки портфеля потрібен курс USD.*", "The USD rate is required to value the portfolio"),
    (r"Невідомий тікер (.*)", r"Unknown ticker \1"),
    (r"Невідомий тип експорту: (.*)", r"Unknown export type: \1"),
]


def translate_error(message: str, lang: str) -> str:
    """Англійський варіант повідомлення про помилку (для lang='en'), інакше оригінал."""
    if lang != "en":
        return message
    for pattern, replacement in _ERROR_PATTERNS:
        if re.fullmatch(pattern, message, flags=re.S):
            return re.sub(pattern, replacement, message, flags=re.S)
    return message
