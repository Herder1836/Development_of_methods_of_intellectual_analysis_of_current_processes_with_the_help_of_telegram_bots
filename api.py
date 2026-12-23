"""
Веб-сервер: віддає сторінку міні-застосунку Telegram та JSON API з аналізом.

  GET /                          -- сторінка міні-застосунку (webapp/index.html)
  GET /health                    -- перевірка живості (для хостингу/моніторингу)
  GET /api/tickers               -- список активів
  GET /api/analysis/<ticker>     -- повний аналіз активу (див. analysis.analyze)
  GET /api/validation/<ticker>   -- перевірка прогнозів: горизонти 1/3/7 днів, тест Діболда-Маріано, покриття інтервалу
  GET /api/research/<ticker>     -- залежність точності від глибини історії та частоти зрізу ФНЧ
  GET /api/journal/<ticker>      -- реальна похибка методів за журналом прогнозів
  GET /api/correlation           -- матриця кореляцій (?field=price|market_cap|volume&mode=levels|returns)
  GET /api/acf/<ticker>          -- автокореляційна функція (?field=&mode=)
  GET /api/spectrum/<ticker>     -- спектр (?field=price|market_cap|volume)
  GET /api/classify/<ticker>     -- класифікація напрямку руху (дерево, kNN, Баєс)
  GET /api/clusters              -- кластеризація криптоактивів K-Means (?k=2)
  GET /api/compare               -- два активи на одному графіку (?a=BTC&b=ETH&days=90)
  GET /api/export/<вид>          -- CSV: history, forecast, metrics, validation, correlation, portfolio
  GET /api/me                    -- перевірка входу через Telegram (id, мова, список активів)
  GET/POST /api/portfolio        -- портфель користувача (потрібен підпис initData Telegram)
  GET/POST /api/watchlist        -- список активів користувача (потрібен підпис initData)

Параметр ?lang=uk|en задає мову повідомлень про помилки та заголовків CSV.

Сервер лише читає БД; дані туди кладе collector. Важкі обчислення кешуються.
"""

from flask import Flask, Response, jsonify, request, send_from_directory

import compare as compare_module
import correlation
import evaluation
import exports
import journal
import portfolio
import spectral
import subscriptions
import telegram_auth
import validation
from analysis import analyze
from cache import ttl_cache
from classification import classify_direction
from clustering import cluster_assets
from config import ALL_TICKERS, ASSET_NAMES, BOT_TOKEN, PORT, WEBAPP_DIR
from i18n import normalize_lang, translate_error

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024   # тіла запитів невеликі; решту відсікаємо
app.json.sort_keys = False   # зберігаємо порядок методів: від нього залежать кольори на графіках

HEAVY_TTL = 1800   # секунд: дослідження й моделі змінюються повільно


@app.after_request
def no_cache(response):
    """Дані змінюються щохвилини -- не даємо браузеру кешувати API."""
    if response.mimetype == "application/json":
        response.headers["Cache-Control"] = "no-store"
    return response


def _ticker_or_404(ticker: str):
    ticker = ticker.upper()
    if ticker not in ALL_TICKERS:
        return None, (jsonify({"error": "unknown ticker"}), 404)
    return ticker, None


def _lang() -> str:
    return normalize_lang(request.args.get("lang"))


def _guarded(compute):
    """Перетворює помилки розрахунку на зрозумілі відповіді JSON (мовою ?lang=)."""
    try:
        return jsonify(compute())
    except ValueError as e:                # замало даних, неправильні параметри
        return jsonify({"error": translate_error(str(e), _lang())}), 400
    except RuntimeError as e:              # не встановлена бібліотека тощо
        return jsonify({"error": translate_error(str(e), _lang())}), 501


def _auth():
    """
    Користувач Telegram за підписаним initData (заголовок X-Telegram-Init-Data або
    параметр ?init=). None, якщо підпис невірний або прострочений.
    """
    init_data = request.headers.get("X-Telegram-Init-Data") or request.args.get("init", "")
    return telegram_auth.verify_init_data(init_data, BOT_TOKEN)


def _unauthorized():
    return jsonify({"error": "unauthorized"}), 401


@app.get("/")
def index():
    return send_from_directory(WEBAPP_DIR, "index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/tickers")
def tickers():
    return jsonify([
        {"ticker": t, "name": ASSET_NAMES[t][0], "kind": ASSET_NAMES[t][1]}
        for t in ALL_TICKERS
    ])


@app.get("/api/analysis/<ticker>")
def analysis(ticker):
    ticker, error = _ticker_or_404(ticker)
    if error:
        return error
    result = analyze(ticker)
    if result is None:
        return jsonify({"error": "no data yet"}), 404
    return jsonify(result)


@app.get("/api/validation/<ticker>")
def validation_summary(ticker):
    ticker, error = _ticker_or_404(ticker)
    if error:
        return error
    return _guarded(lambda: ttl_cache(("validation", ticker), HEAVY_TTL, lambda: validation.validate(ticker)))


@app.get("/api/research/<ticker>")
def research(ticker):
    ticker, error = _ticker_or_404(ticker)
    if error:
        return error
    return _guarded(lambda: ttl_cache(("research", ticker), HEAVY_TTL, lambda: {
        "ticker": ticker,
        "depth": evaluation.evaluate_depth_sensitivity(ticker),
        "cutoff": evaluation.evaluate_cutoff_sensitivity(ticker),
    }))


@app.get("/api/journal/<ticker>")
def journal_summary(ticker):
    ticker, error = _ticker_or_404(ticker)
    if error:
        return error
    return _guarded(lambda: journal.summary(ticker))


@app.get("/api/correlation")
def correlation_matrix():
    field = request.args.get("field", "price")
    mode = request.args.get("mode", "levels")
    return _guarded(lambda: ttl_cache(("corr", field, mode), 300,
                                      lambda: correlation.correlation_matrix(field, mode)))


@app.get("/api/acf/<ticker>")
def acf(ticker):
    ticker, error = _ticker_or_404(ticker)
    if error:
        return error
    field = request.args.get("field", "price")
    mode = request.args.get("mode", "returns")
    return _guarded(lambda: correlation.autocorrelation(ticker, field, mode))


@app.get("/api/spectrum/<ticker>")
def spectrum(ticker):
    ticker, error = _ticker_or_404(ticker)
    if error:
        return error
    field = request.args.get("field", "price")
    return _guarded(lambda: spectral.spectrum(ticker, field))


@app.get("/api/classify/<ticker>")
def classify(ticker):
    ticker, error = _ticker_or_404(ticker)
    if error:
        return error
    return _guarded(lambda: ttl_cache(("classify", ticker), HEAVY_TTL,
                                      lambda: classify_direction(ticker)))


@app.get("/api/clusters")
def clusters():
    try:
        k = int(request.args.get("k", "2"))
    except ValueError:
        return jsonify({"error": "k має бути цілим числом"}), 400
    return _guarded(lambda: ttl_cache(("clusters", k), HEAVY_TTL, lambda: cluster_assets(k)))


@app.get("/api/compare")
def compare_assets():
    a, b = request.args.get("a", "").upper(), request.args.get("b", "").upper()
    try:
        days = int(request.args.get("days", "90"))
    except ValueError:
        days = 90
    return _guarded(lambda: compare_module.compare(a, b, max(0, days)))


_TRUE = ("1", "true", "yes")


@app.get("/api/export/<kind>")
def export(kind):
    """CSV-файл. Параметри: ticker, field, mode, lang, excel=1 (роздільник «;» і десяткова кома)."""
    if kind not in exports.KINDS:
        return jsonify({"error": translate_error(f"Невідомий тип експорту: {kind}", _lang())}), 404
    holdings = None
    if kind == "portfolio":
        user = _auth()
        if not user:
            return _unauthorized()
        holdings = subscriptions.list_holdings(user["user_id"])
    try:
        name, data = exports.export_csv(
            kind, request.args.get("ticker", "").upper(), request.args.get("field", "price"),
            request.args.get("mode", "levels"), holdings, _lang(), request.args.get("excel", "") in _TRUE)
    except ValueError as e:
        return jsonify({"error": translate_error(str(e), _lang())}), 400
    return Response(data, mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


@app.get("/api/me")
def me():
    user = _auth()
    if not user:
        return _unauthorized()
    chat_id = user["user_id"]
    return jsonify({"user_id": chat_id, "lang": subscriptions.get_lang(chat_id) or normalize_lang(user["lang"]),
                    "watchlist": subscriptions.list_watch(chat_id)})


MAX_HOLDINGS = 20
MAX_AMOUNT = 1e12


def _number(value):
    """Число з JSON (не bool, скінченне) або None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value == value and abs(value) < float("inf") else None


@app.route("/api/portfolio", methods=["GET", "POST"])
def portfolio_api():
    user = _auth()
    if not user:
        return _unauthorized()
    chat_id = user["user_id"]
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        ticker = str(body.get("ticker", "")).upper()
        amount, cost = _number(body.get("amount")), body.get("cost")
        cost = None if cost is None else _number(cost)
        if ticker not in ALL_TICKERS or amount is None or not 0 <= amount <= MAX_AMOUNT \
                or (body.get("cost") is not None and (cost is None or cost <= 0)):
            return jsonify({"error": "bad request"}), 400
        held = [h[0] for h in subscriptions.list_holdings(chat_id)]
        if amount > 0 and ticker not in held and len(held) >= MAX_HOLDINGS:
            return jsonify({"error": "limit"}), 400
        subscriptions.set_holding(chat_id, ticker, amount, cost)
    holdings = subscriptions.list_holdings(chat_id)
    if not holdings:
        return jsonify({"empty": True, "positions": []})
    return _guarded(lambda: portfolio.valuation(holdings))


@app.route("/api/watchlist", methods=["GET", "POST"])
def watchlist_api():
    user = _auth()
    if not user:
        return _unauthorized()
    chat_id = user["user_id"]
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        ticker = str(body.get("ticker", "")).upper()
        if ticker not in ALL_TICKERS:
            return jsonify({"error": "bad request"}), 400
        if body.get("on", True):
            subscriptions.add_watch(chat_id, ticker)
        else:
            subscriptions.remove_watch(chat_id, ticker)
    return jsonify({"watchlist": subscriptions.list_watch(chat_id)})


def run_api():
    """
    Запуск сервера (викликається з run.py в окремому потоці).
    Якщо встановлено waitress -- використовується він (production-сервер,
    працює і на Windows); інакше -- вбудований сервер Flask лише для розробки.
    """
    try:
        from waitress import serve
    except ImportError:
        print("[УВАГА] waitress не встановлено: працює сервер Flask для розробки "
              "(pip install waitress).")
        app.run(host="0.0.0.0", port=PORT, use_reloader=False)
    else:
        serve(app, host="0.0.0.0", port=PORT, threads=4)


if __name__ == "__main__":
    run_api()
