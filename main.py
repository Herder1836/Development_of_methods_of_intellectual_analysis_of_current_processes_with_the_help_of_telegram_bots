"""
Точка входу для ДОСЛІДЖЕННЯ (без бота): повний конвеєр методики.

  1) довантаження історії курсів у БД;
  2) порівняння методів (walk-forward): MAE / RMSE / MAPE / точність напрямку;
  3) дослідження: глибина історії, частота зрізу ФНЧ;
  4) кореляційний, спектральний аналіз, класифікація, кластеризація;
  5) побудова графіків у папку charts/.

Запуск:  python main.py
Бот + міні-застосунок:  python run.py
"""

import clustering
import classification
import validation
import correlation
from charts import (plot_acf, plot_correlation_heatmap, plot_cutoff_sensitivity,
                    plot_depth_sensitivity, plot_horizons, plot_forecast_comparison, plot_mape_all_assets,
                    plot_methods_metrics_bar, plot_price_history, plot_spectrum)
from collector import backfill_history
from config import ALL_TICKERS, ASSET_NAMES, CHARTS_DIR
from database import init_db
from evaluation import evaluate_methods_on_ticker, print_comparison_table
from forecasting import SHORT_NAMES


def _safe(title, func, *args):
    """Крок дослідження не повинен зупиняти весь конвеєр."""
    try:
        return func(*args)
    except (ValueError, RuntimeError) as e:
        print(f"[ПРОПУЩЕНО] {title}: {e}")


def main():
    init_db()
    backfill_history()  # повторний запуск дублікатів не створює

    all_results = {}
    for ticker in ALL_TICKERS:
        print(f"\n=== Порівняння методів для {ticker} ===")
        results = evaluate_methods_on_ticker(ticker)
        all_results[ticker] = results
        if results:
            print_comparison_table(results)

    print("\n=== Валідація прогнозів: горизонти 1/3/7 днів, тест Діболда-Маріано, покриття інтервалу ===")
    print("(★ значуще краще за наївний, ▼ значуще гірше, p<0,05; cov -- покриття 80 % інтервалу)")
    for ticker in ALL_TICKERS:
        res = _safe(f"валідація {ticker}", validation.validate, ticker)
        if not res:
            continue
        iv = res["interval"]
        print(f"\n{ticker}: {res['n_targets']} цільових днів, {res['n_tests']} тестів (поправка Бонферроні); "
              f"інтервал: σ={iv['default_kind']}, найкраще калібрує {iv['best_kind']}")
        print(f"{'Метод':<14}" + "".join(f"{'MAPE ' + str(h) + 'д':>11}{'p':>8}{'cov':>6}" for h in res["horizons"]))
        for m in res["methods"]:
            line = f"{SHORT_NAMES[m['method']]:<14}"
            for h in res["horizons"]:
                x = m["by_horizon"][str(h)]
                mark = {"better": "★", "worse": "▼"}.get(x["verdict"], " ")
                p = "—" if x["dm_p"] is None else f"{x['dm_p']:.3f}"
                c = x["intervals"][res["interval"]["default_kind"]]["coverage_%"]
                cov = "—" if c is None else f"{c:.0f}"
                line += f"{x['mape']:>10.2f}{mark}{p:>8}{cov:>6}"
            print(line)

    crypto = [t for t in ALL_TICKERS if ASSET_NAMES[t][1] == "crypto"]
    print("\n=== Кореляційний аналіз (ціна, прирости) ===")
    matrix = _safe("кореляція", correlation.correlation_matrix, "price", "returns")
    if matrix:
        print("      " + " ".join(f"{t:>6}" for t in matrix["tickers"]))
        for t, row in zip(matrix["tickers"], matrix["matrix"]):
            print(f"{t:>6}" + " ".join(f"{v:6.2f}" for v in row))

    print("\n=== Кластеризація (K-Means, k=2) ===")
    clusters = _safe("кластеризація", clustering.cluster_assets, 2)
    if clusters:
        for c in clusters["clusters"]:
            print(f"Кластер {c['id']}: {', '.join(c['members'])} "
                  f"(волатильність {c['volatility_%']}%, кореляція з BTC {c['corr_btc_returns']})")
        print(f"Силует: {clusters['silhouette']}")
        if clusters["stablecoins_separated"] is not None:
            print(f"Стейблкоїни відокремлено: {clusters['stablecoins_separated']}")

    print("\n=== Класифікація напрямку руху ===")
    for ticker in ("BTC", "ETH"):
        res = _safe(f"класифікація {ticker}", classification.classify_direction, ticker)
        if res:
            print(f"{ticker}: навч. {res['n_train']}, перевірка {res['n_test']}, "
                  f"базовий клас '{res['baseline']['class']}' {res['baseline']['accuracy_%']}%")
            for m in res["models"]:
                print(f"  {m['model']:<28} acc {m['accuracy_%']:>5}%  prec {m['precision_%']:>5}%  "
                      f"rec {m['recall_%']:>5}%  F1 {m['f1_%']:>5}%")

    print("\n=== Побудова графіків ===")
    for ticker in ALL_TICKERS:
        plot_price_history(ticker)
        plot_forecast_comparison(ticker)
        plot_methods_metrics_bar(all_results[ticker], ticker)
    plot_mape_all_assets(all_results)

    for field, mode in (("price", "levels"), ("price", "returns"),
                        ("market_cap", "levels"), ("volume", "levels")):
        _safe(f"кореляція {field}/{mode}", plot_correlation_heatmap, field, mode)
    for ticker in ("BTC", "ETH"):
        for field in ("price", "volume"):
            _safe(f"спектр {ticker}/{field}", plot_spectrum, ticker, field)
        _safe(f"ACF {ticker}", plot_acf, ticker, "returns")
        _safe(f"ACF {ticker}", plot_acf, ticker, "levels")
        _safe(f"глибина {ticker}", plot_depth_sensitivity, ticker)
        _safe(f"горизонти {ticker}", plot_horizons, ticker)
        _safe(f"частота зрізу {ticker}", plot_cutoff_sensitivity, ticker)

    print(f"\nГотово! Графіки збережено у папці {CHARTS_DIR}")


if __name__ == "__main__":
    main()
