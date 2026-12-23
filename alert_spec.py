"""
Розбір аргументів команди /alert.

  /alert BTC 80000        -- ціна досягла значення (напрямок визначається за поточною ціною)
  /alert BTC +5%          -- ціна зросла щонайменше на 5 % (за добу)
  /alert BTC -5% 7d       -- ціна впала щонайменше на 5 % за 7 днів
  /alert BTC rsi<30       -- RSI опустився до 30 (перепроданість); rsi>70 -- перекупленість
"""

import re
from dataclasses import dataclass

from config import ALL_TICKERS

MAX_WINDOW_DAYS = 30


class AlertSyntaxError(ValueError):
    """code: usage / ticker / value."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass
class AlertSpec:
    ticker: str
    metric: str                 # 'price' | 'change' | 'rsi'
    direction: str = None       # 'above' | 'below'; для ціни визначається за поточним значенням
    target: float = 0.0
    window: int = 1


_RSI = re.compile(r"rsi\s*([<>]=?)?\s*(\d+(?:\.\d+)?)")
_CHANGE = re.compile(r"([+-]?\d+(?:\.\d+)?)\s*%(?:\s*(\d+)\s*(?:d|д)\w*)?")


def parse_alert(args: list) -> AlertSpec:
    if len(args) < 2:
        raise AlertSyntaxError("usage")
    ticker = args[0].upper()
    if ticker not in ALL_TICKERS:
        raise AlertSyntaxError("ticker")
    rest = " ".join(args[1:]).strip().lower().replace(",", ".")

    m = _RSI.fullmatch(rest)
    if m:
        value = float(m.group(2))
        if not 0 < value < 100:
            raise AlertSyntaxError("value")
        operator = m.group(1)
        below = operator.startswith("<") if operator else value <= 50
        return AlertSpec(ticker, "rsi", "below" if below else "above", value)

    if "%" in rest:
        m = _CHANGE.fullmatch(rest)
        if not m:
            raise AlertSyntaxError("usage")
        value = float(m.group(1))
        window = int(m.group(2)) if m.group(2) else 1
        if value == 0 or not 1 <= window <= MAX_WINDOW_DAYS:
            raise AlertSyntaxError("value")
        return AlertSpec(ticker, "change", "below" if value < 0 else "above", value, window)

    try:
        value = float(rest.replace(" ", "").replace("$", ""))
    except ValueError:
        raise AlertSyntaxError("usage")
    if value <= 0:
        raise AlertSyntaxError("value")
    return AlertSpec(ticker, "price", None, value)
