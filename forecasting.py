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
       посібника Одегова М.А., Бабіча Ю.О. (розд. 6.8).
"""

import numpy as np

from config import SMA_FORECAST_WINDOW, STRUCT_MAX_DEGREE, STRUCT_TRAIN_PART
from indicators import calc_sma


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
                       part: float = STRUCT_TRAIN_PART) -> dict:
    """
    Алгоритм 6.2: перебір частот зрізу ФНЧ. Для кожної частоти виконується
    алгоритм 6.1, обирається пара (частота зрізу, ступінь полінома) з
    найменшою похибкою на контрольній вибірці, після чого поліном
    уточнюється за ВСІМА відфільтрованими даними.

    Частота зрізу задається номером гармоніки k_cut (скільки перших
    гармонік ДПФ зберігається): на коротких рядах це зручніше за «цикли на
    рік», бо не залежить від довжини ряду.
    """
    y = np.asarray(prices, dtype=float)
    n = len(y)
    tau = np.arange(n) / (n - 1)
    best = None
    for k_cut in range(2, n // 2 + 2):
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


# Реєстр методів: назва (для таблиць і графіків) -> функція
METHODS = {
    "Поліноміальна апроксимація": method_polynomial,
    "Ковзне середнє (SMA-5)": method_moving_average,
    "Лінійна регресія": method_linear_regression,
    "Наївний (останнє значення)": method_naive,
    "Метод Хольта": method_holt,
    "Структурна ідентифікація з ФНЧ": method_structural_lpf,
}

# Назва методу-еталона для порівняння
BASELINE_METHOD = "Наївний (останнє значення)"
