"""
Валідація прогнозів: наскільки їм можна вірити.

Для горизонтів 1, 3 і 7 днів (walk-forward, ті самі цільові дні для всіх
горизонтів і методів) рахується:

  1. MAPE кожного методу та його відношення до наївного прогнозу;
  2. тест Діболда-Маріано (з поправкою Харві-Леибурна-Ньюболда): чи
     статистично значуща різниця точності методу й наївного прогнозу;
  3. фактичне покриття 80 % інтервалу для трьох способів оцінки
     волатильності (постійна, EWMA, GARCH) -- у якій частці випадків факт
     справді потрапив у смугу;
  4. стабільність: результат по кожному з послідовних блоків (за
     замовчуванням 3 x 30 днів), щоб видно було, чи перевага не з'явилась
     в одному «вдалому» вікні.

Інтервал перевіряється чесно, «поза вибіркою»: на момент кожного прогнозу
використовуються лише похибки й доходності, відомі до нього.
"""

import numpy as np

import volatility
from config import (BLOCK_DAYS, FORECAST_DAYS, INTERVAL_SIGMA, MIN_TRAIN_DAYS, SIGMA_WINDOW,
                    TRAIN_DEPTH, VALIDATION_TARGETS, VOL_DEPTH)
from database import get_daily_series
from forecasting import BASELINE_METHOD, METHODS, forecast_cached

HORIZONS = (1, 3, 7)
MIN_SIGMA_ERRORS = 5       # мінімум похибок для оцінки сигми
ALPHA = 0.05               # рівень значущості тесту Діболда-Маріано
MIN_DM_SAMPLE = 8
NOMINAL = 80


def _window(prices: np.ndarray, end: int, depth: int) -> np.ndarray:
    return prices[max(0, end - depth):end]


def diebold_mariano(base_errors, method_errors, h: int):
    """
    Тест Діболда-Маріано рівності точності двох прогнозів (квадратична втрата)
    з поправкою Харві-Леибурна-Ньюболда для малих вибірок. Порівнюється
    метод (method) з еталоном (base).

    Для горизонту h похибки автокорельовані до лагу h-1, тому дисперсія
    різниці втрат оцінюється з урахуванням цих лагів (прямокутне ядро).
    Повертає (статистика, p-value двобічне, середня різниця втрат) або None,
    якщо тест порахувати не можна. Середня різниця > 0 означає, що метод
    точніший за еталон.
    """
    from scipy import stats
    d = np.asarray(base_errors, dtype=float) ** 2 - np.asarray(method_errors, dtype=float) ** 2
    n = len(d)
    if n < MIN_DM_SAMPLE:
        return None
    mean = d.mean()
    centered = d - mean
    variance = float(np.sum(centered * centered) / n)
    for lag in range(1, h):
        variance += 2 * float(np.sum(centered[lag:] * centered[:-lag]) / n)
    variance /= n
    if variance <= 1e-18:
        return None                      # різниця втрат нульова або оцінка дисперсії невалідна
    statistic = mean / np.sqrt(variance)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    statistic *= correction
    p_value = 2 * (1 - stats.t.cdf(abs(statistic), df=n - 1))
    return float(statistic), float(p_value), float(mean)


def validate(ticker: str, horizons=HORIZONS, n_targets: int = VALIDATION_TARGETS,
             depth: int = TRAIN_DEPTH) -> dict:
    """Повна валідація всіх методів для одного активу."""
    dates, values = get_daily_series(ticker)
    prices = np.array(values, dtype=float)
    n, max_h = len(prices), max(horizons)
    if max_h > FORECAST_DAYS:
        raise ValueError(f"Горизонт не може перевищувати {FORECAST_DAYS} днів")
    n_targets = min(n_targets, n - MIN_TRAIN_DAYS - (max_h - 1))
    if n_targets < MIN_DM_SAMPLE:
        raise ValueError(f"Для валідації замало даних: є {n} днів, потрібно щонайменше "
                         f"{MIN_TRAIN_DAYS + max_h - 1 + MIN_DM_SAMPLE}")

    first_target = n - n_targets
    # Прогнози з кожної точки o будуються один раз на max_h кроків і використовуються
    # для всіх горизонтів: ціль t при горизонті h береться з точки o = t - h + 1.
    first_origin = max(MIN_TRAIN_DAYS, first_target - max_h + 1 - SIGMA_WINDOW)
    paths = {name: {} for name in METHODS}
    for origin in range(first_origin, n):
        forecasts = forecast_cached(_window(prices, origin, depth), FORECAST_DAYS)
        for name in METHODS:
            paths[name][origin] = forecasts[name][:max_h]

    # відносні похибки на крок уперед у кожній точці та доходності -- для оцінки сигми
    one_step = {name: {o: (p[0] - prices[o]) / prices[o] for o, p in by_origin.items()}
                for name, by_origin in paths.items()}
    ret = np.concatenate([[np.nan], np.diff(np.log(prices))])      # ret[k] -- доходність дня k

    vol_cache = {}
    def vol_at(origin, kind):
        if (origin, kind) not in vol_cache:
            known = ret[max(1, origin - VOL_DEPTH):origin]
            vol_cache[(origin, kind)] = volatility.vol_forecast(known, max_h, kind)
        return vol_cache[(origin, kind)]

    kinds = volatility.KINDS
    targets = range(first_target, n)
    errors = {name: {} for name in METHODS}
    interval = {name: {h: {k: [0, []] for k in kinds} for h in horizons} for name in METHODS}   # [влучань, ширини]
    for name in METHODS:
        for h in horizons:
            errs = []
            for t in targets:
                o = t - h + 1
                pred = paths[name][o][h - 1]
                errs.append((pred - prices[t]) / prices[t])
                ks = [k for k in range(o - SIGMA_WINDOW, o) if k in one_step[name]]
                if len(ks) < MIN_SIGMA_ERRORS:
                    continue
                past_errors = [one_step[name][k] for k in ks]
                known_returns = ret[max(1, o - VOL_DEPTH):o]
                for kind in kinds:
                    vol = None if kind == "constant" else vol_at(o, kind)
                    half = volatility.half_widths(known_returns, past_errors, h, kind, vol)[h - 1]
                    hit = pred * (1 - half) <= prices[t] <= pred * (1 + half)
                    interval[name][h][kind][0] += int(hit)
                    interval[name][h][kind][1].append(2 * half * 100)
            errors[name][h] = np.array(errs)

    mape = {name: {h: float(np.mean(np.abs(errors[name][h])) * 100) for h in horizons} for name in METHODS}
    n_tests = (len(METHODS) - 1) * len(horizons)

    # стабільність: MAPE на кожному з послідовних блоків (горизонт 1 день)
    n_blocks = max(1, n_targets // BLOCK_DAYS)
    size = n_targets // n_blocks
    cuts = [(b * size, (b + 1) * size if b < n_blocks - 1 else n_targets) for b in range(n_blocks)]
    target_dates = dates[first_target:]
    block_ranges = [f"{target_dates[a][5:]}…{target_dates[b - 1][5:]}" for a, b in cuts]
    block_mape = {name: [float(np.mean(np.abs(errors[name][horizons[0]][a:b])) * 100) for a, b in cuts]
                  for name in METHODS}

    def interval_stats(name, h, kind):
        hits, widths = interval[name][h][kind]
        return (hits / len(widths) * 100, float(np.mean(widths)), len(widths)) if widths else (None, None, 0)

    methods = []
    for name in METHODS:
        by_horizon = {}
        for h in horizons:
            base = mape[BASELINE_METHOD][h]
            item = {"mape": round(mape[name][h], 3),
                    "vs_naive": round(mape[name][h] / base, 3) if base else None,
                    "dm_stat": None, "dm_p": None, "dm_p_adj": None, "verdict": None, "strong": False,
                    "intervals": {}}
            for kind in kinds:
                cov, width, n_cov = interval_stats(name, h, kind)
                item["intervals"][kind] = {"coverage_%": None if cov is None else round(cov, 1),
                                           "width_%": None if width is None else round(width, 2),
                                           "n": n_cov}
            if name != BASELINE_METHOD:
                test = diebold_mariano(errors[BASELINE_METHOD][h], errors[name][h], h)
                if test:
                    stat, p, diff = test
                    adjusted = min(1.0, p * n_tests)       # поправка Бонферроні на всі тести
                    item.update(dm_stat=round(stat, 3), dm_p=round(p, 4), dm_p_adj=round(adjusted, 4),
                                verdict="ns" if p >= ALPHA else ("better" if diff > 0 else "worse"),
                                strong=bool(adjusted < ALPHA))
            by_horizon[str(h)] = item
        base_blocks = block_mape[BASELINE_METHOD]
        methods.append({
            "method": name, "by_horizon": by_horizon,
            "blocks": {"mape": [round(v, 3) for v in block_mape[name]],
                       "beats_naive": int(sum(a < b for a, b in zip(block_mape[name], base_blocks)))
                       if name != BASELINE_METHOD else None},
        })

    # який спосіб оцінки волатильності краще відповідає заявленим 80 %
    summary = {}
    for kind in kinds:
        devs, covs = [], []
        for name in METHODS:
            for h in horizons:
                c = methods[list(METHODS).index(name)]["by_horizon"][str(h)]["intervals"][kind]["coverage_%"]
                if c is not None:
                    devs.append(abs(c - NOMINAL))
                    covs.append(c)
        summary[kind] = {"mean_abs_dev": round(float(np.mean(devs)), 2) if devs else None,
                         "mean_coverage": round(float(np.mean(covs)), 1) if covs else None}
    best_kind = min((k for k in kinds if summary[k]["mean_abs_dev"] is not None),
                    key=lambda k: summary[k]["mean_abs_dev"], default=None)

    best = min(METHODS, key=lambda m: mape[m][horizons[0]])
    return {"ticker": ticker, "horizons": list(horizons), "n_targets": int(n_targets),
            "depth": depth, "nominal": NOMINAL, "sigma_window": SIGMA_WINDOW, "n_tests": n_tests,
            "baseline": BASELINE_METHOD, "best_method": best, "methods": methods,
            "blocks": {"n": n_blocks, "size": size, "ranges": block_ranges},
            "interval": {"default_kind": INTERVAL_SIGMA, "best_kind": best_kind, "kinds": summary}}
