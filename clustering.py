"""
Кластеризація активів алгоритмом K-Means (розд. 8 посібника).

Кожен криптоактив описується трьома ознаками: волатильність (СКВ добових
приростів), кореляція приростів з BTC і кореляція рівнів ціни з BTC (остання
-- як у табл. 6.4). Ознаки стандартизуються. Якщо серед активів є стейблкоїни,
очікується (висновок 1 розд. 6), що вони відокремляться від решти.
"""

import numpy as np

from config import ALL_TICKERS, ASSET_NAMES, STABLECOINS
from correlation import aligned_series


def cluster_assets(k: int = 2) -> dict:
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        raise RuntimeError("Потрібна бібліотека scikit-learn: pip install scikit-learn")

    crypto = [t for t in ALL_TICKERS if ASSET_NAMES[t][1] == "crypto"]
    used, _, prices = aligned_series(crypto, "price")
    if "BTC" not in used:
        raise ValueError("Для кластеризації потрібен BTC як опорний актив")
    if not 2 <= k < len(used):
        raise ValueError(f"k має бути від 2 до {len(used) - 1}")

    returns = np.diff(np.log(prices), axis=0)
    btc = used.index("BTC")
    features = []
    for i in range(len(used)):
        with np.errstate(invalid="ignore", divide="ignore"):
            corr_returns = np.corrcoef(returns[:, i], returns[:, btc])[0, 1]
            corr_levels = np.corrcoef(prices[:, i], prices[:, btc])[0, 1]
        features.append([float(np.std(returns[:, i])),
                         float(np.nan_to_num(corr_returns)), float(np.nan_to_num(corr_levels))])
    features = np.array(features)

    scaled = StandardScaler().fit_transform(features)
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(scaled)
    silhouette = float(silhouette_score(scaled, labels))

    clusters = []
    for c in range(k):
        idx = [i for i in range(len(used)) if labels[i] == c]
        clusters.append({
            "members": [used[i] for i in idx],
            "volatility_%": round(float(features[idx, 0].mean() * 100), 2),
            "corr_btc_returns": round(float(features[idx, 1].mean()), 2),
            "corr_btc_levels": round(float(features[idx, 2].mean()), 2),
        })
    clusters.sort(key=lambda c: c["volatility_%"])
    for number, cluster in enumerate(clusters, 1):
        cluster["id"] = number
    present = STABLECOINS & set(used)
    separated = None   # перевірка має сенс лише тоді, коли стейблкоїни є серед активів
    if present:
        stable_cluster = next(c for c in clusters if present & set(c["members"]))
        separated = bool(present <= set(stable_cluster["members"])
                         and len(stable_cluster["members"]) <= len(present) + 1)
    return {"k": k, "silhouette": round(silhouette, 3), "clusters": clusters,
            "stablecoins_separated": separated}
