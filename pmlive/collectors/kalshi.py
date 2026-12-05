"""Kalshi public market data (no API key needed for reads).

Kalshi splits data into live and historical tiers: markets settled (and
trades made) before GET /historical/cutoff are only served by the
/historical/* endpoints. Every function here tries the right tier.

Game-winner events (e.g. KXNBAGAME-26DEC04SASDAL) hold one binary market
per team ("San Antonio wins", "Dallas wins").
"""
from __future__ import annotations

import re
from datetime import date, datetime, timezone

import pandas as pd

from ..http import client

BASE = "https://api.elections.kalshi.com/trade-api/v2"
_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
_EVT_DATE = re.compile(r"-(\d{2})([A-Z]{3})(\d{2})")


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def event_date(event_ticker: str) -> date | None:
    m = _EVT_DATE.search(event_ticker)
    if not m:
        return None
    return date(2000 + int(m.group(1)), _MONTHS[m.group(2)], int(m.group(3)))


def cutoff() -> dict:
    d = client().get(f"{BASE}/historical/cutoff") or {}
    return {k: pd.Timestamp(v) for k, v in d.items()}


def list_events(series: str, max_pages: int = 200) -> list[dict]:
    """All events in a series (live and historical; events are never archived)."""
    out, cursor = [], None
    for _ in range(max_pages):
        d = client().get(f"{BASE}/events", {"series_ticker": series, "limit": 200, "cursor": cursor})
        if not d:
            break
        out.extend(d.get("events", []))
        cursor = d.get("cursor")
        if not cursor:
            break
    return out


def event_markets(event_ticker: str) -> tuple[list[dict], bool]:
    """Markets of an event and whether they came from the historical tier."""
    d = client().get(f"{BASE}/markets", {"event_ticker": event_ticker, "limit": 100})
    mk = (d or {}).get("markets") or []
    if mk:
        return mk, False
    d = client().get(f"{BASE}/historical/markets", {"event_ticker": event_ticker, "limit": 100}, cache=True)
    return (d or {}).get("markets") or [], True


def market_side_name(m: dict) -> str:
    """The team a 'X wins' market pays out on."""
    t = m.get("yes_sub_title") or ""
    if t and t != m.get("no_sub_title"):
        return t
    title = m.get("title") or ""
    if title.endswith(" wins"):
        return title[: -len(" wins")]
    # Older format: ticker suffix is the team code.
    return m["ticker"].rsplit("-", 1)[-1]


def _px(block: dict | None, key: str):
    if not block:
        return None
    return _f(block.get(f"{key}_dollars", block.get(key)))


def candles(series: str, ticker: str, start: datetime, end: datetime, historical: bool,
            period_min: int = 1) -> pd.DataFrame:
    """1-minute candles: last-trade OHLC plus yes bid/ask at each minute close."""
    params = {"start_ts": int(start.timestamp()), "end_ts": int(end.timestamp()), "period_interval": period_min}
    path = f"historical/markets/{ticker}/candlesticks" if historical else f"series/{series}/markets/{ticker}/candlesticks"
    final = end < datetime.now(timezone.utc)
    d = client().get(f"{BASE}/{path}", params, cache=final and historical) or {}
    rows = []
    for c in d.get("candlesticks", []):
        p, bid, ask = c.get("price"), c.get("yes_bid"), c.get("yes_ask")
        rows.append({
            "ts": pd.Timestamp(c["end_period_ts"], unit="s", tz="UTC"),
            "close": _px(p, "close"), "mean": _px(p, "mean"),
            "high": _px(p, "high"), "low": _px(p, "low"),
            "bid": _px(bid, "close"), "ask": _px(ask, "close"),
            "bid_low": _px(bid, "low"), "ask_high": _px(ask, "high"),
            "volume": _f(c.get("volume_fp", c.get("volume"))),
            "open_interest": _f(c.get("open_interest_fp", c.get("open_interest"))),
        })
    return pd.DataFrame(rows)


def trades(ticker: str, start: datetime, end: datetime, historical: bool, max_pages: int = 500) -> pd.DataFrame:
    path = "historical/trades" if historical else "markets/trades"
    out, cursor = [], None
    for _ in range(max_pages):
        d = client().get(f"{BASE}/{path}", {
            "ticker": ticker, "limit": 1000, "cursor": cursor,
            "min_ts": int(start.timestamp()), "max_ts": int(end.timestamp()),
        }, cache=historical)
        if not d:
            break
        for t in d.get("trades", []):
            out.append({
                "ts": pd.Timestamp(t["created_time"]),
                "yes_price": _f(t.get("yes_price_dollars", t.get("yes_price"))),
                "count": _f(t.get("count_fp", t.get("count"))),
                "taker_side": t.get("taker_side"),
            })
        cursor = d.get("cursor")
        if not cursor:
            break
    df = pd.DataFrame(out)
    if not df.empty:
        df = df.sort_values("ts").reset_index(drop=True)
    return df


def orderbook(ticker: str, depth: int = 10) -> dict:
    """Live book. Kalshi lists resting bids for YES and for NO; the YES ask is
    1 - best NO bid."""
    d = client().get(f"{BASE}/markets/{ticker}/orderbook", {"depth": depth}) or {}
    ob = d.get("orderbook_fp") or d.get("orderbook") or {}

    def lv(key):
        raw = ob.get(f"{key}_dollars") or ob.get(key) or []
        return sorted(((_f(p), _f(q)) for p, q in raw), key=lambda x: -x[0])

    yes, no = lv("yes"), lv("no")
    return {
        "yes_bids": yes,                                   # [(price, qty)] best first
        "yes_asks": [(round(1 - p, 4), q) for p, q in no],  # derived from NO bids
    }
