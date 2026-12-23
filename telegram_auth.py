"""
Перевірка підпису initData міні-застосунку Telegram.

Міні-застосунок передає серверу рядок initData, підписаний токеном бота
(HMAC-SHA256). Лише якщо підпис сходиться, ми довіряємо id користувача в ньому і
віддаємо його особисті дані (портфель, список активів). Алгоритм -- за
документацією Telegram Web Apps: секретний ключ = HMAC_SHA256("WebAppData",
bot_token), підписується відсортований рядок "ключ=значення" без поля hash.
"""

import hashlib
import hmac
import json
import time
from urllib.parse import parse_qsl

MAX_AGE_SEC = 2 * 24 * 3600     # initData старше двох діб не приймається
MAX_FUTURE_SEC = 300            # і з «майбутнього» -- теж (розбіжність годинників)


def verify_init_data(init_data: str, bot_token: str, now: float = None):
    """
    Повертає {"user_id": int, "lang": str|None}, якщо initData дійсні, інакше None.
    """
    if not init_data or not bot_token:
        return None
    fields = dict(parse_qsl(init_data, keep_blank_values=True))
    received = fields.pop("hash", None)
    if not received:
        return None
    check_string = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    expected = hmac.new(secret, check_string.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, received):
        return None
    try:
        age = (now or time.time()) - int(fields.get("auth_date", "0"))
        user = json.loads(fields["user"])
        user_id = int(user["id"])
    except (KeyError, ValueError, TypeError):
        return None
    if age > MAX_AGE_SEC or age < -MAX_FUTURE_SEC:
        return None
    return {"user_id": user_id, "lang": user.get("language_code")}
