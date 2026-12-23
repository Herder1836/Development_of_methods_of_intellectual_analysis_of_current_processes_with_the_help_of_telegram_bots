"""
Спектральний аналіз (розд. 3 і 6.6 посібника): пошук прихованих періодичностей.

Ряд очищується від постійної складової й лінійного тренду (інакше їх амплітуда
на кілька порядків перевищує решту спектра), множиться на вікно Ханна (щоб
зменшити «розтікання» спектра) і розкладається ДПФ. Результат -- амплітуда
гармонік залежно від періоду в днях.

Для валют НБУ спектр не рахується: їхні вихідні заповнені останнім курсом,
і це створило б хибний пік на періоді 7 днів.
"""

import numpy as np

from config import ASSET_NAMES
from database import FIELDS, get_daily_series


def spectrum(ticker: str, field: str = "price", days: int = None) -> dict:
    if field not in FIELDS:
        raise ValueError(f"Невідома характеристика: {field}")
    if ASSET_NAMES.get(ticker, (ticker, "crypto"))[1] != "crypto":
        raise ValueError("Спектральний аналіз доступний лише для криптовалют "
                         "(у валют НБУ немає даних за вихідні)")
    dates, values = get_daily_series(ticker, field=field)
    if days:
        dates, values = dates[-days:], values[-days:]
    n = len(values)
    if n < 30:
        raise ValueError("Для спектра потрібно щонайменше 30 днів історії")

    y = np.array(values, dtype=float)
    t = np.arange(n)
    y = y - np.polyval(np.polyfit(t, y, 1), t)          # прибираємо сталу й лінійний тренд
    window = np.hanning(n)
    spec = np.fft.rfft(y * window)
    amplitude = 2 * np.abs(spec) / window.sum()
    k = np.arange(len(amplitude))

    keep = k >= 1                                        # k=0 -- стала складова, вже прибрана
    periods = n / k[keep]
    amps = amplitude[keep]
    # масштабуємо до 0..100 % від найбільшої гармоніки: порівнювати зручніше, ніж у доларах
    rel = amps / amps.max() * 100 if amps.max() > 0 else amps

    median = float(np.median(amps)) or 1e-12
    peaks = []
    for i in range(1, len(amps) - 1):
        if amps[i] > amps[i - 1] and amps[i] > amps[i + 1]:
            peaks.append({"period_days": round(float(periods[i]), 1),
                          "relative_%": round(float(rel[i]), 1),
                          "ratio_to_median": round(float(amps[i] / median), 1)})
    peaks.sort(key=lambda p: -p["relative_%"])

    band = (periods >= 6) & (periods <= 8)              # область тижневого циклу
    weekly = round(float(amps[band].max() / median), 1) if band.any() else None
    return {
        "ticker": ticker, "field": field, "n": int(n),
        "periods": [round(float(p), 2) for p in periods],
        "amplitude_rel": [round(float(v), 2) for v in rel],
        "peaks": peaks[:3],
        "weekly_ratio": weekly,
    }
