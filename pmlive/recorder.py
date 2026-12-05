"""Record live order books + live scores for in-progress games.

Neither venue gives historical order-book depth for free, and the edges you
care about in-game (arbs, stale quotes after big plays) live in the book.
Run this during games to build your own L2 dataset:

    python -m pmlive.cli record --league nba --interval 3 --hours 6

Writes gzip JSON lines to data/live/<league>/<YYYY-MM-DD>.jsonl.gz, one line
per game per poll. Polymarket's two outcome books mirror each other, so only
the home token's book is stored.
"""
from __future__ import annotations

import gzip
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone

from .collectors import espn, kalshi, polymarket
from .http import DATA_DIR
from .leagues import League
from .match import KalshiIndex, assign_kalshi_markets, find_polymarket

log = logging.getLogger("pmlive.recorder")


def _live_state(league: League, day: date) -> dict[str, dict]:
    """espn_id -> lightweight live state from the scoreboard (not cached)."""
    from .http import client
    params = {"dates": day.strftime("%Y%m%d"), "limit": 500}
    if league.espn_groups:
        params["groups"] = league.espn_groups
    d = client().get(f"{espn.BASE}/{league.espn_path}/scoreboard", params) or {}
    out = {}
    for e in d.get("events", []):
        comp = e["competitions"][0]
        st = e["status"]
        sc = {c["homeAway"]: c.get("score") for c in comp["competitors"]}
        out[str(e["id"])] = {
            "state": st["type"].get("state"), "period": st.get("period"), "clock": st.get("displayClock"),
            "home_score": sc.get("home"), "away_score": sc.get("away"),
            "situation": comp.get("situation"),  # last play, possession (football), etc.
        }
    return out


def record(league: League, interval_s: float = 5.0, hours: float = 6.0) -> None:
    day = date.today()
    out_dir = DATA_DIR / "live" / league.key
    out_dir.mkdir(parents=True, exist_ok=True)
    kidx = KalshiIndex(league)
    targets: dict[str, dict] = {}
    last_refresh = 0.0
    stop_at = time.time() + hours * 3600
    pool = ThreadPoolExecutor(max_workers=8)

    def refresh():
        for g in espn.scoreboard(league, day):
            if g["espn_id"] in targets or g["completed"]:
                continue
            ev = kidx.find(g)
            pm = find_polymarket(league, g)
            t = {"game": g, "k": {}, "pm": None}
            if ev:
                mk, _ = kalshi.event_markets(ev["event_ticker"])
                t["k"] = {s: m["ticker"] for s, m in assign_kalshi_markets(g, mk).items()}
            if pm:
                t["pm"] = pm[2]["tokens"]["home"]
            targets[g["espn_id"]] = t
            log.info("tracking %s@%s kalshi=%s pm=%s", g["away"]["abbr"], g["home"]["abbr"], bool(t["k"]), bool(t["pm"]))

    def snap(eid: str, t: dict, live: dict) -> dict:
        row = {"ts": datetime.now(timezone.utc).isoformat(), "espn_id": eid, **live}
        for s, tk in t["k"].items():
            try:
                row[f"k_{s}"] = kalshi.orderbook(tk, depth=10)
            except Exception as e:
                row[f"k_{s}_err"] = repr(e)
        if t["pm"]:
            try:
                row["pm_home"] = polymarket.book(t["pm"])
            except Exception as e:
                row["pm_err"] = repr(e)
        return row

    path = out_dir / f"{day.isoformat()}.jsonl.gz"
    log.info("recording to %s", path)
    while time.time() < stop_at:
        t0 = time.time()
        if t0 - last_refresh > 300:
            refresh()
            last_refresh = t0
        live = _live_state(league, day)
        active = {eid: t for eid, t in targets.items() if (live.get(eid) or {}).get("state") == "in"}
        if active:
            rows = list(pool.map(lambda kv: snap(kv[0], kv[1], live[kv[0]]), active.items()))
            with gzip.open(path, "at") as f:
                for r in rows:
                    f.write(json.dumps(r, default=str) + "\n")
        elif targets and all((live.get(e) or {}).get("state") == "post" for e in targets):
            log.info("all tracked games final; stopping")
            break
        time.sleep(max(0.0, interval_s - (time.time() - t0)))
