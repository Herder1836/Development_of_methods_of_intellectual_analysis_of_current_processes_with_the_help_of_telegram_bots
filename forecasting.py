"""
Методи прогнозування курсу.

Кожен метод має однаковий інтерфейс: (prices, steps_ahead) -> масив прогнозу.
Щоб додати новий метод, достатньо написати функцію й внести її в METHODS --
решта системи (порівняння, графіки, бот, міні-застосунок) підхопить її
автоматично.

Методи:
  1-3. Поліноміальна апроксимація, ковзне середнє, лінійна регресія;
  4.   Наївний прогноз (останнє значення) -- ЕТАЛОН: будь-який метод має
       бути точнішим за нього, інакше від нього немає користі;
  5.   Метод Хольта (експоненційне згладжування з трендом);
  6.   Структурна ідентифікація з ФНЧ -- алгоритми 6.1-6.2 з навчального
       посібника Одегова М.А., Бабіча Ю.О. (розд. 6.8);
  7.   ETS із загасаючим трендом (statsmodels) -- класичний сильний еталон;
  8.   ARIMA(1,1,1) (statsmodels);
  9-10. Ансамблі: медіана всіх методів і середнє «стійких» методів.
       Склад ансамблів задано наперед, а не підібрано за результатами --
       інакше ансамбль підганяється під ті самі дані, на яких його перевіряють.
"""

import hashlib
import threading
import warnings
from collections import OrderedDict

import numpy as np

from config import SMA_FORECAST_WINDOW, STRUCT_MAX_DEGREE, STRUCT_TRAIN_PART
from indicators import calc_sma

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
except ImportError:          # statsmodels не встановлено -- методи 7-8 і ансамблі просто не підключаються
    ARIMA = ExponentialSmoothing = None


# ---------------------------------------------------------------------
# Базові методи
# ---------------------------------------------------------------------

def method_polynomial(prices: np.ndarray, steps_ahead: int, degree: int = 2) -> np.ndarray:
    """Метод 1: поліноміальна апроксимація (numpy.polyfit)."""
    t = np.arange(len(prices))
    coeffs = np.polyfit(t, prices, degree)
    poly = np.poly1d(coeffs)
    future_t = np.arange(len(prices), len(prices) + steps_ahead)
    return poly(future_t)


def method_moving_average(prices: np.ndarray, steps_ahead: int,
                          window: int = SMA_FORECAST_WINDOW) -> np.ndarray:
    """Метод 2: останнє значення SMA(window), продовжене вперед (плоский прогноз)."""
    sma = calc_sma(prices, window)
    return np.full(steps_ahead, sma[-1])


def method_linear_regression(prices: np.ndarray, steps_ahead: int) -> np.ndarray:
    """Метод 3: лінійна регресія (поліном 1-го ступеня)."""
    return method_polynomial(prices, steps_ahead, degree=1)


def method_naive(prices: np.ndarray, steps_ahead: int) -> np.ndarray:
    """Метод 4 (еталон): «завтра буде як сьогодні» -- останнє значення ряду."""
    return np.full(steps_ahead, float(prices[-1]))


# ---------------------------------------------------------------------
# Метод Хольта
# ---------------------------------------------------------------------

_HOLT_ALPHAS = np.linspace(0.1, 0.9, 9)
_HOLT_BETAS = (0.05, 0.1, 0.2, 0.3, 0.5)


def _holt_run(y: np.ndarray, alpha: float, beta: float):
    """Один прохід методу Хольта: повертає (сума квадратів похибок, рівень, тренд)."""
    level, trend = float(y[0]), float(y[1] - y[0])
    sse = 0.0
    for value in y[1:]:
        prediction = level + trend
        sse += (value - prediction) ** 2
        new_level = alpha * value + (1 - alpha) * prediction
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    return sse, level, trend


def method_holt(prices: np.ndarray, steps_ahead: int) -> np.ndarray:
    """
    Метод 5: подвійне експоненційне згладжування (Хольта).
    Параметри alpha (рівень) і beta (тренд) підбираються перебором по сітці
    за мінімумом суми квадратів похибок прогнозу на крок уперед.
    """
    y = np.asarray(prices, dtype=float)
    best = min(((_holt_run(y, a, b), a, b) for a in _HOLT_ALPHAS for b in _HOLT_BETAS),
               key=lambda item: item[0][0])
    (_, level, trend), _, _ = best
    return level + trend * np.arange(1, steps_ahead + 1)


# ---------------------------------------------------------------------
# Структурна ідентифікація з ФНЧ (алгоритми 6.1-6.2 посібника)
# ---------------------------------------------------------------------

def lpf_trend(y: np.ndarray, k_cut: int, remove_line: bool = True) -> np.ndarray:
    """
    Тренд ряду після низькочастотної фільтрації: з частотного спектра (ДПФ)
    залишаються гармоніки з номерами 0..k_cut-1, решта обнуляється.

    remove_line=True: перед ДПФ віднімається пряма, що з'єднує перший і
    останній відліки, а після зворотного ДПФ вона додається назад. ДПФ
    вважає ряд періодичним, тому різкий «стрибок» між кінцями трендового
    ряду дає хибні коливання (ефект Гіббса) саме на краю, від якого
    будується прогноз; віднімання прямої це усуває.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    line = np.linspace(y[0], y[-1], n) if remove_line else np.zeros(n)
    spectrum = np.fft.rfft(y - line)
    spectrum[k_cut:] = 0
    return np.fft.irfft(spectrum, n) + line


def structure_ident(tau: np.ndarray, y_real: np.ndarray, y_filtered: np.ndarray,
                    max_degree: int = STRUCT_MAX_DEGREE, part: float = STRUCT_TRAIN_PART):
    """
    Алгоритм 6.1: структурна ідентифікація на класі поліномів ступеня 0..max_degree.
    Вибірка ділиться на пробну (перші `part`) і контрольну (решта). Поліном
    підбирається за відфільтрованим рядом на пробній частині, а якість
    оцінюється за ПОВНИМИ даними на контрольній -- тобто за здатністю моделі
    екстраполювати. Обирається ступінь із найменшою СКВ на контрольній вибірці.

    Відмінності від Лістингу 6.8: критерій -- середньоквадратична похибка
    (дисперсія не бачить систематичного зсуву), контрольна частина береться
    без пропуску першого відліку, аргумент нормований на [0, 1] для
    стійкості поліномів вищих ступенів.

    Повертає (оптимальний ступінь, СКВ на контрольній вибірці).
    """
    n1 = int(len(tau) * part)
    train_tau, train_y = tau[:n1], y_filtered[:n1]
    control_tau, control_y = tau[n1:], y_real[n1:]
    best_degree, best_error = 0, np.inf
    for degree in range(min(max_degree, n1 - 1) + 1):
        coeffs = np.polyfit(train_tau, train_y, degree)
        error = float(np.sqrt(np.mean((control_y - np.polyval(coeffs, control_tau)) ** 2)))
        if error < best_error:
            best_degree, best_error = degree, error
    return best_degree, best_error


def fit_structural_lpf(prices: np.ndarray, max_degree: int = STRUCT_MAX_DEGREE,
                       part: float = STRUCT_TRAIN_PART, k_cuts=None) -> dict:
    """
    Алгоритм 6.2: перебір частот зрізу ФНЧ. Для кожної частоти виконується
    алгоритм 6.1, обирається пара (частота зрізу, ступінь полінома) з
    найменшою похибкою на контрольній вибірці, після чого поліном
    уточнюється за ВСІМА відфільтрованими даними.

    Частота зрізу задається номером гармоніки k_cut (скільки перших
    гармонік ДПФ зберігається): на коротких рядах це зручніше за «цикли на
    рік», бо не залежить від довжини ряду.

    k_cuts: набір частот зрізу для перебору (за замовчуванням усі можливі);
    якщо передати одне значення, частота зрізу фіксується -- так вивчається
    чутливість прогнозу до частоти зрізу ФНЧ.
    """
    y = np.asarray(prices, dtype=float)
    n = len(y)
    tau = np.arange(n) / (n - 1)
    best = None
    candidates = range(2, n // 2 + 2) if k_cuts is None else k_cuts
    for k_cut in candidates:
        filtered = lpf_trend(y, k_cut)
        degree, error = structure_ident(tau, y, filtered, max_degree, part)
        if best is None or error < best["control_error"]:
            best = {"k_cut": k_cut, "degree": degree, "control_error": error, "filtered": filtered}
    best["coeffs"] = np.polyfit(tau, best["filtered"], best["degree"])
    best["n"] = n
    return best


def method_structural_lpf(prices: np.ndarray, steps_ahead: int) -> np.ndarray:
    """Метод 6: прогноз екстраполяцією оптимального полінома (алгоритм 6.2)."""
    model = fit_structural_lpf(prices)
    n = model["n"]
    future_tau = np.arange(n, n + steps_ahead) / (n - 1)
    return np.polyval(model["coeffs"], future_tau)


def structural_forecast_fixed_cutoff(prices: np.ndarray, steps_ahead: int, k_cut: int) -> np.ndarray:
    """Прогноз методом 6 із ЗАФІКСОВАНОЮ частотою зрізу (для аналізу чутливості)."""
    model = fit_structural_lpf(prices, k_cuts=[k_cut])
    n = model["n"]
    return np.polyval(model["coeffs"], np.arange(n, n + steps_ahead) / (n - 1))


# ---------------------------------------------------------------------
# Класичні моделі (statsmodels)
# ---------------------------------------------------------------------

def method_ets_damped(prices: np.ndarray, steps_ahead: int) -> np.ndarray:
    """
    Метод 7: експоненційне згладжування з адитивним загасаючим трендом (ETS)
    за логарифмами цін; параметри підбираються методом максимальної
    правдоподібності. Тренд поступово «згасає», тому довгий прогноз не
    летить у нескінченність, як у лінійної регресії. Якщо підгонка не вдалася,
    повертається наївний прогноз.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(np.log(prices), trend="add", damped_trend=True,
                                       initialization_method="heuristic").fit()
            return np.exp(fit.forecast(steps_ahead))
    except Exception:  # noqa: BLE001 -- збій оптимізатора не має валити розрахунок
        return method_naive(prices, steps_ahead)


def method_arima(prices: np.ndarray, steps_ahead: int) -> np.ndarray:
    """
    Метод 8: ARIMA(1,1,1) без дрейфу за логарифмами цін. Одне диференціювання
    робить ряд стаціонарним, AR і MA компоненти ловлять короткострокову
    інерцію приростів. Якщо підгонка не вдалася -- наївний прогноз.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ARIMA(np.log(prices), order=(1, 1, 1), trend="n").fit()
            return np.exp(fit.forecast(steps_ahead))
    except Exception:  # noqa: BLE001
        return method_naive(prices, steps_ahead)


# ---------------------------------------------------------------------
# Реєстри методів і ансамблі
# ---------------------------------------------------------------------

# Окремі методи: назва (для таблиць і графіків) -> функція
BASE_METHODS = {
    "Поліноміальна апроксимація": method_polynomial,
    "Ковзне середнє (SMA-5)": method_moving_average,
    "Лінійна регресія": method_linear_regression,
    "Наївний (останнє значення)": method_naive,
    "Метод Хольта": method_holt,
    "Структурна ідентифікація з ФНЧ": method_structural_lpf,
}
if ExponentialSmoothing is not None:
    BASE_METHODS["ETS (загасаючий тренд)"] = method_ets_damped
    BASE_METHODS["ARIMA(1,1,1)"] = method_arima

# «Стійкі» методи -- ті, що не екстраполюють тренд агресивно (склад задано наперед)
STABLE_MEMBERS = ("Наївний (останнє значення)", "Метод Хольта", "ETS (загасаючий тренд)", "ARIMA(1,1,1)")

ENSEMBLES = {
    "Ансамбль (медіана всіх)": lambda base: np.median(np.array(list(base.values())), axis=0),
    "Ансамбль (стійкі методи)": lambda base: np.mean(
        np.array([base[n] for n in STABLE_MEMBERS if n in base]), axis=0),
}


def forecast_all(prices: np.ndarray, steps_ahead: int) -> dict:
    """
    Прогнози ВСІХ методів (разом з ансамблями) за одним викликом: кожен
    окремий метод обчислюється один раз, ансамблі збираються з його результатів.
    Саме цю функцію використовують оцінка, валідація й журнал -- вони не
    повинні перераховувати ті самі моделі для кожного ансамблю.
    """
    base = {name: np.asarray(func(prices, steps_ahead), dtype=float)
            for name, func in BASE_METHODS.items()}
    combined = {name: np.asarray(combine(base), dtype=float) for name, combine in ENSEMBLES.items()}
    return {**base, **combined}


def _ensemble_method(name: str):
    def method(prices: np.ndarray, steps_ahead: int) -> np.ndarray:
        return forecast_all(prices, steps_ahead)[name]
    method.__name__ = f"ensemble_{len(name)}"
    return method


_CACHE_LIMIT = 8000
_forecast_cache = OrderedDict()
_cache_lock = threading.Lock()


def forecast_cached(window: np.ndarray, steps_ahead: int = 7) -> dict:
    """
    forecast_all із кешем: прогноз повністю визначається вікном історії, тож для
    однакового вікна (за вмістом) його не потрібно рахувати вдруге. Оцінка,
    валідація й журнал беруть ті самі вікна, а нові дні додають лише кілька
    нових вікон -- це робить перерахунок майже миттєвим. Повертає словник
    {метод: масив}; не змінюйте повернуті масиви.
    """
    window = np.ascontiguousarray(window, dtype=float)
    key = (hashlib.blake2b(window.tobytes(), digest_size=16).digest(), steps_ahead)
    with _cache_lock:
        hit = _forecast_cache.get(key)
        if hit is not None:
            _forecast_cache.move_to_end(key)
            return hit
    result = forecast_all(window, steps_ahead)
    with _cache_lock:
        _forecast_cache[key] = result
        while len(_forecast_cache) > _CACHE_LIMIT:
            _forecast_cache.popitem(last=False)
    return result


# Реєстр усіх методів (окремі + ансамблі): назва -> функція (prices, steps) -> прогноз
METHODS = {**BASE_METHODS, **{name: _ensemble_method(name) for name in ENSEMBLES}}


# Короткі назви для вузьких таблиць (бот, консоль)
SHORT_NAMES = {
    "Поліноміальна апроксимація": "Поліном",
    "Ковзне середнє (SMA-5)": "SMA-5",
    "Лінійна регресія": "Лін. регресія",
    "Наївний (останнє значення)": "Наївний",
    "Метод Хольта": "Хольт",
    "Структурна ідентифікація з ФНЧ": "ФНЧ-структ.",
    "ETS (загасаючий тренд)": "ETS",
    "ARIMA(1,1,1)": "ARIMA",
    "Ансамбль (медіана всіх)": "Анс. медіана",
    "Ансамбль (стійкі методи)": "Анс. стійкі",
}

# Назва методу-еталона для порівняння
BASELINE_METHOD = "Наївний (останнє значення)"
