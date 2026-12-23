"""
Класифікація напрямку руху (розд. 7 посібника): чи зросте курс завтра?

Ознаки -- на основі технічних індикаторів (indicators.py), цільова змінна:
1 -- наступного дня курс вищий, 0 -- нижчий (дні без змін відкидаються).
Моделі: дерево рішень, k найближчих сусідів, наївний баєсів класифікатор.
Вибірка ділиться ХРОНОЛОГІЧНО (без перемішування, щоб не «підглядати» в
майбутнє): перші 70 % днів -- навчання, решта -- перевірка. Метрики --
accuracy, precision, recall, F1 для класу «зростання» та порівняння з
тривіальним класифікатором «завжди найчастіший клас навчальної вибірки».
"""

import numpy as np

from database import get_daily_series
from indicators import calc_ema, calc_rsi

FEATURES = ["r1", "r3", "r7", "rsi14", "sma5_dev", "sma20_dev", "vol7"]
MIN_ROWS = 40
TRAIN_PART = 0.7


def build_dataset(prices: np.ndarray):
    """Матриця ознак X і міток y; ознаки в день t використовують лише дані до t."""
    p = np.asarray(prices, dtype=float)
    log_p = np.log(p)
    X, y = [], []
    for t in range(20, len(p) - 1):
        change = p[t + 1] - p[t]
        if change == 0:
            continue
        daily = np.diff(log_p[t - 7:t + 1])
        X.append([
            log_p[t] - log_p[t - 1],
            log_p[t] - log_p[t - 3],
            log_p[t] - log_p[t - 7],
            calc_rsi(p[t - 14:t + 1]) / 100,
            p[t] / p[t - 4:t + 1].mean() - 1,
            p[t] / p[t - 19:t + 1].mean() - 1,
            float(np.std(daily)),
        ])
        y.append(1 if change > 0 else 0)
    return np.array(X), np.array(y)


def classify_direction(ticker: str) -> dict:
    try:
        from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                     precision_score, recall_score)
        from sklearn.naive_bayes import GaussianNB
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        raise RuntimeError("Потрібна бібліотека scikit-learn: pip install scikit-learn")

    _, values = get_daily_series(ticker)
    X, y = build_dataset(np.array(values, dtype=float))
    if len(y) < MIN_ROWS:
        raise ValueError(f"Замало даних для класифікації: є {len(y)} прикладів, потрібно {MIN_ROWS}")
    split = int(len(y) * TRAIN_PART)
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]
    if len(set(y_train)) < 2:
        raise ValueError("У навчальній вибірці лише один клас -- класифікація неможлива")

    models = {
        "Дерево рішень": DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=0),
        "k найближчих сусідів (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Наївний Баєс": GaussianNB(),
    }
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        results.append({
            "model": name,
            "accuracy_%": round(accuracy_score(y_test, pred) * 100, 1),
            "precision_%": round(precision_score(y_test, pred, zero_division=0) * 100, 1),
            "recall_%": round(recall_score(y_test, pred, zero_division=0) * 100, 1),
            "f1_%": round(f1_score(y_test, pred, zero_division=0) * 100, 1),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        })
    majority = int(round(y_train.mean()))
    baseline_acc = round(float(np.mean(y_test == majority)) * 100, 1)
    return {
        "ticker": ticker, "features": FEATURES,
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "share_up_test_%": round(float(y_test.mean()) * 100, 1),
        "baseline": {"class": "зростання" if majority else "падіння", "accuracy_%": baseline_acc},
        "models": results,
    }
