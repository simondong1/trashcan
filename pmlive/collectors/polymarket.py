"""Polymarket public data.

- gamma-api: events/markets metadata (sports games have a `moneyline` market)
- clob: price history per outcome token, live order books
- data-api v2: individual trades, with the trader's wallet (proxy_wallet)

Moneyline markets have two outcome tokens (one per team). Prices of the two
tokens sum to ~1, so we convert everything to P(home team wins).
"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone

import pandas as pd

from ..http import client
from ..leagues import League

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"


def events_on(league: League, day: date) -> list[dict]:
    d = client().get(f"{GAMMA}/events", {
        "tag_id": league.pm_tag_id, "event_date": day.isoformat(), "limit": 200,
    }, cache=day < date.today()) or []
    return [e for e in d if e.get("slug", "").startswith(league.pm_sport + "-")]


def moneyline(event: dict) -> dict | None:
    for m in event.get("markets", []):
        if m.get("sportsMarketType") == "moneyline":
            return m
    return None


def parse_outcomes(m: dict) -> list[tuple[str, str]]:
    """[(outcome_name, token_id), ...] in outcome order."""
    names = m.get("outcomes")
    toks = m.get("clobTokenIds")
    names = json.loads(names) if isinstance(names, str) else names
    toks = json.loads(toks) if isinstance(toks, str) else toks
    return list(zip(names or [], toks or []))


def price_history(token_id: str, start: datetime, end: datetime, fidelity_min: int = 1) -> pd.DataFrame:
    """Price points (roughly per minute) for one outcome token."""
    final = end < datetime.now(timezone.utc)
    d = client().get(f"{CLOB}/prices-history", {
        "market": token_id, "startTs": int(start.timestamp()), "endTs": int(end.timestamp()),
        "fidelity": fidelity_min,
    }, cache=final) or {}
    h = d.get("history") or []
    df = pd.DataFrame(h, columns=["t", "p"])
    if df.empty:
        return pd.DataFrame(columns=["ts", "price"])
    df["ts"] = pd.to_datetime(df["t"], unit="s", utc=True)
    return df.rename(columns={"p": "price"})[["ts", "price"]].sort_values("ts").reset_index(drop=True)


def trades(condition_id: str, start: datetime, end: datetime, max_pages: int = 400) -> pd.DataFrame:
    """Trades on a market, newest first from the API; we stop paging once we
    are past `start`. Includes the wallet of the user on each fill."""
    out, cursor = [], None
    final = end < datetime.now(timezone.utc)
    lo, hi = start.timestamp(), end.timestamp()
    for _ in range(max_pages):
        d = client().get(f"{DATA}/v2/trades", {
            "conditionId": condition_id, "limit": 500, "cursor": cursor,
        }, cache=final) or {}
        page = d.get("data") or []
        for t in page:
            ts = t.get("timestamp")
            if ts is None or not (lo <= ts <= hi):
                continue
            out.append({
                "ts": pd.Timestamp(ts, unit="s", tz="UTC"),
                "token_id": t.get("token_id"),
                "outcome": t.get("outcome"),
                "side": t.get("side"),
                "price": t.get("price"),
                "size": t.get("size"),
                "wallet": t.get("proxy_wallet"),
            })
        pg = d.get("pagination") or {}
        cursor = pg.get("next_cursor")
        if not page or not pg.get("has_more") or not cursor or min(t.get("timestamp") or hi for t in page) < lo:
            break
    df = pd.DataFrame(out)
    if not df.empty:
        df = df.sort_values("ts").reset_index(drop=True)
    return df


def book(token_id: str) -> dict:
    d = client().get(f"{CLOB}/book", {"token_id": token_id}) or {}

    def lv(side, rev):
        return sorted(((float(x["price"]), float(x["size"])) for x in d.get(side, [])), key=lambda x: x[0], reverse=rev)

    return {"bids": lv("bids", True), "asks": lv("asks", False), "ts": d.get("timestamp")}
