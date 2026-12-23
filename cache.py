"""Невеликий потокобезпечний кеш із часом життя для «важких» обчислень API."""

import threading
import time

_store = {}
_lock = threading.Lock()


def ttl_cache(key, ttl_sec: int, compute):
    """Повертає збережений результат compute(), якщо він свіжіший за ttl_sec секунд."""
    now = time.monotonic()
    with _lock:
        hit = _store.get(key)
    if hit and now - hit[0] < ttl_sec:
        return hit[1]
    value = compute()
    with _lock:
        _store[key] = (now, value)
    return value
