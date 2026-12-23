"""
Волатильність для інтервалу прогнозу.

Постійна сигма (СКВ похибок за останні дні) не реагує на зміну режиму:
після спокійного місяця вона занижена перед сплеском, а після сплеску --
завищена. Тому крім неї доступні дві адаптивні оцінки за логарифмічними
доходностями:

  ewma  -- експоненційно зважена дисперсія (RiskMetrics, lambda = 0,94):
           свіжі дні важать більше, прогноз дисперсії далі стала;
  garch -- GARCH(1,1) з таргетуванням дисперсії: прогноз дисперсії
           повертається до довгострокового рівня, а накопичена за h днів
           дисперсія є сумою добових (ширина смуги росте не строго як sqrt(h)).

Ширина інтервалу методу = z * scale * sigma_h, де sigma_h -- накопичена
сигма доходності за h днів, а scale = СКВ похибок методу / СКВ доходностей
за останні SIGMA_WINDOW днів (для наївного прогнозу scale = 1; для методів,
що помиляються більше, смуга ширша).
"""

import numpy as np

from config import SIGMA_WINDOW

Z80 = 1.2816          # квантиль нормального розподілу для двобічного 80 % інтервалу
EWMA_LAMBDA = 0.94
MIN_GARCH_RETURNS = 60
KINDS = ("constant", "ewma", "garch")


def log_returns(prices) -> np.ndarray:
    prices = np.asarray(prices, dtype=float)
    return np.diff(np.log(prices))


def _rms(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean(x * x))) if len(x) else float("nan")


def _ewma_variance(returns: np.ndarray) -> float:
    """Прогноз дисперсії на наступний день за EWMA."""
    variance = float(np.mean(returns[:10] ** 2)) if len(returns) >= 10 else float(np.mean(returns ** 2))
    for r in returns:
        variance = EWMA_LAMBDA * variance + (1 - EWMA_LAMBDA) * r * r
    return variance


def _garch_fit(returns: np.ndarray):
    """
    GARCH(1,1) з таргетуванням дисперсії: omega = V(1 - alpha - beta), де V --
    вибіркова дисперсія. Параметри alpha, beta підбираються методом максимальної
    правдоподібності. Повертає (alpha, beta, V, прогноз дисперсії на завтра)
    або None, якщо підгонка не вдалася.
    """
    from scipy.optimize import minimize
    r = returns - returns.mean()
    V = float(np.mean(r * r))
    if V <= 0:
        return None

    def run(alpha, beta):
        omega = V * (1 - alpha - beta)
        var = V
        nll = 0.0
        for x in r:
            nll += np.log(var) + x * x / var
            var = omega + alpha * x * x + beta * var
        return nll, var

    def objective(params):
        alpha, beta = params
        if alpha + beta >= 0.999:
            return 1e10
        return run(alpha, beta)[0]

    result = minimize(objective, x0=[0.08, 0.88], bounds=[(1e-4, 0.4), (0.3, 0.998)], method="L-BFGS-B")
    alpha, beta = result.x
    if not np.isfinite(result.fun) or alpha + beta >= 0.999:
        return None
    return float(alpha), float(beta), V, float(run(alpha, beta)[1])


def vol_forecast(returns, h_max: int, kind: str) -> np.ndarray:
    """
    Накопичена сигма доходності за h = 1..h_max днів (масив довжини h_max).
    kind: 'ewma' або 'garch' (для 'garch' за браком даних -- запасний варіант ewma).
    """
    returns = np.asarray(returns, dtype=float)
    steps = np.arange(1, h_max + 1)
    if kind == "garch" and len(returns) >= MIN_GARCH_RETURNS:
        fit = _garch_fit(returns)
        if fit:
            alpha, beta, V, next_var = fit
            persistence = alpha + beta
            daily = V + persistence ** (steps - 1) * (next_var - V)
            return np.sqrt(np.cumsum(daily))
    return np.sqrt(_ewma_variance(returns) * steps)


def half_widths(returns, errors, h_max: int, kind: str, vol=None) -> np.ndarray:
    """
    Пів-ширина 80 % інтервалу (у частках прогнозу) для горизонтів 1..h_max.

    returns -- доходності, відомі на момент прогнозу; errors -- відносні похибки
    методу на крок уперед у попередніх точках; vol -- готовий результат
    vol_forecast (щоб не рахувати його для кожного методу окремо).
    """
    steps = np.arange(1, h_max + 1)
    errors = np.asarray(errors, dtype=float)[-SIGMA_WINDOW:]
    if kind == "constant":
        return Z80 * _rms(errors) * np.sqrt(steps)
    recent = np.asarray(returns, dtype=float)[-SIGMA_WINDOW:]
    scale = _rms(errors) / _rms(recent) if _rms(recent) > 0 else 1.0
    if vol is None:
        vol = vol_forecast(returns, h_max, kind)
    return Z80 * scale * vol
