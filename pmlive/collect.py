"""Download everything for finished games into data/games/<league>/<espn_id>/.

Per game:
  meta.json                 teams, result, pregame line, matched market ids
  plays.parquet             ESPN play-by-play with wall-clock + ESPN win prob
  kalshi_{home,away}_candles.parquet   1-min bid/ask/last for each team market
  kalshi_{home,away}_trades.parquet    every fill with taker side
  pm_home_prices.parquet    Polymarket price history of the home token
  pm_trades.parquet         Polymarket fills with wallet addresses
"""
from __future__ import annotations

import json
import logging
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .collectors import espn, kalshi, polymarket
from .http import DATA_DIR
from .leagues import League
from .match import KalshiIndex, assign_kalshi_markets, find_polymarket

log = logging.getLogger("pmlive.collect")

PRE_WINDOW = pd.Timedelta(minutes=45)
POST_WINDOW = pd.Timedelta(minutes=20)


PM_MATCHER_VERSION = 2  # bump when match.find_polymarket changes; old games get re-matched


def _pm_trades(condition_id: str, home_token: str, t0, t1) -> pd.DataFrame:
    tr = polymarket.trades(condition_id, t0, t1)
    if not tr.empty:
        # Convert to the home-win probability scale.
        is_home = tr["token_id"] == home_token
        tr["home_price"] = tr["price"].where(is_home, 1 - tr["price"])
        # BUY home token or SELL away token = betting on home.
        tr["bet_home"] = (is_home & (tr["side"] == "BUY")) | (~is_home & (tr["side"] == "SELL"))
    return tr


def _collect_polymarket(league: League, game: dict, meta: dict, gdir: Path, t0, t1, trades: bool) -> None:
    for f in ("pm_home_prices.parquet", "pm_trades.parquet"):
        (gdir / f).unlink(missing_ok=True)
    meta.pop("polymarket", None)
    meta.pop("polymarket_error", None)
    meta["pm_matcher"] = PM_MATCHER_VERSION
    try:
        found = find_polymarket(league, game)
        if found:
            ev, m, info = found
            meta["polymarket"] = {"event_slug": ev.get("slug"), "condition_id": m.get("conditionId"),
                                  **{f"{s}_token": t for s, t in info["tokens"].items()},
                                  "names": info["names"], "fees": m.get("feeSchedule"),
                                  "outcome_prices": m.get("outcomePrices")}
            ph = polymarket.price_history(info["tokens"]["home"], t0, t1)
            _save(ph, gdir / "pm_home_prices.parquet")
            if trades and m.get("conditionId"):
                _save(_pm_trades(m["conditionId"], info["tokens"]["home"], t0, t1), gdir / "pm_trades.parquet")
    except Exception as e:
        meta["polymarket_error"] = repr(e)
        log.warning("polymarket %s: %s", game["espn_id"], traceback.format_exc(limit=2))


def game_dir(league: League, espn_id: str) -> Path:
    return DATA_DIR / "games" / league.key / espn_id


def _save(df: pd.DataFrame, path: Path) -> None:
    if df is not None and not df.empty:
        df.to_parquet(path, index=False)


def collect_game(league: League, game: dict, kidx: KalshiIndex | None, trades: bool = True,
                 force: bool = False, espn_only: bool = False) -> dict:
    gdir = game_dir(league, game["espn_id"])
    meta_path = gdir / "meta.json"
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text())
        if meta.get("skip") or "window" not in meta:
            if meta.get("season_type") is None and game.get("season_type") is not None:
                meta["season_type"] = game["season_type"]
                meta_path.write_text(json.dumps(meta, indent=1, default=str))
            return meta
        # Incremental updates: re-match Polymarket after matcher changes, and
        # backfill tick trades for games first collected with --no-trades.
        t0, t1 = (pd.Timestamp(x).to_pydatetime() for x in meta["window"])
        changed = False
        if meta.get("season_type") is None and game.get("season_type") is not None:
            meta["season_type"] = game["season_type"]
            changed = True
        if meta.get("pm_matcher") != PM_MATCHER_VERSION:
            _collect_polymarket(league, game, meta, gdir, t0, t1, trades)
            changed = True
        k = meta.get("kalshi") or {}
        if trades and k and not (gdir / "kalshi_home_trades.parquet").exists():
            for s in ("home", "away"):
                if k.get(f"{s}_ticker"):
                    _save(kalshi.trades(k[f"{s}_ticker"], t0, t1, k.get("historical", False)),
                          gdir / f"kalshi_{s}_trades.parquet")
            changed = True
        pm = meta.get("polymarket") or {}
        if trades and pm.get("condition_id") and not (gdir / "pm_trades.parquet").exists():
            _save(_pm_trades(pm["condition_id"], pm["home_token"], t0, t1), gdir / "pm_trades.parquet")
            changed = True
        if changed:
            meta_path.write_text(json.dumps(meta, indent=1, default=str))
        return meta
    gdir.mkdir(parents=True, exist_ok=True)

    summ = espn.summary(league, game["espn_id"], final=True)
    plays = espn.plays_frame(league, summ or {})
    meta = {**game, **espn.pregame_lines(summ or {}), "n_plays": len(plays)}
    h, a = game["home"], game["away"]
    if h.get("winner") is True:
        meta["home_win"] = 1
    elif a.get("winner") is True:
        meta["home_win"] = 0
    else:
        meta["home_win"] = None  # tie / unknown
    if plays.empty:
        meta["skip"] = "no plays"
        meta_path.write_text(json.dumps(meta, indent=1, default=str))
        return meta
    _save(plays, gdir / "plays.parquet")
    if espn_only or plays["ts"].isna().all():
        meta["espn_only"] = True
        meta["pm_matcher"] = PM_MATCHER_VERSION
        meta_path.write_text(json.dumps(meta, indent=1, default=str))
        return meta
    t0 = (plays["ts"].min() - PRE_WINDOW).to_pydatetime()
    t1 = (plays["ts"].max() + POST_WINDOW).to_pydatetime()
    meta["window"] = [t0.isoformat(), t1.isoformat()]

    # ---- Kalshi
    try:
        ev = kidx.find(game) if kidx else None
        if ev:
            mkts, hist = kalshi.event_markets(ev["event_ticker"])
            sides = assign_kalshi_markets(game, mkts)
            meta["kalshi"] = {"event": ev["event_ticker"], "historical": hist,
                              **{f"{s}_ticker": m["ticker"] for s, m in sides.items()},
                              "results": {s: m.get("result") for s, m in sides.items()}}
            for s, m in sides.items():
                _save(kalshi.candles(league.kalshi_series, m["ticker"], t0, t1, hist), gdir / f"kalshi_{s}_candles.parquet")
                if trades:
                    _save(kalshi.trades(m["ticker"], t0, t1, hist), gdir / f"kalshi_{s}_trades.parquet")
    except Exception as e:  # keep going; record what failed
        meta["kalshi_error"] = repr(e)
        log.warning("kalshi %s: %s", game["espn_id"], traceback.format_exc(limit=2))

    _collect_polymarket(league, game, meta, gdir, t0, t1, trades)

    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    return meta


def collect_range(league: League, start: date, end: date, trades: bool = True, workers: int = 4,
                  force: bool = False, espn_only: bool = False) -> list[dict]:
    kidx = None
    if not espn_only:
        log.info("indexing Kalshi %s events", league.kalshi_series)
        kidx = KalshiIndex(league)
    games = []
    d = start
    while d <= end:
        games += [g for g in espn.scoreboard(league, d) if g["completed"]]
        d += timedelta(days=1)
    log.info("%d completed games %s..%s", len(games), start, end)
    metas = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(collect_game, league, g, kidx, trades, force, espn_only): g for g in games}
        for i, f in enumerate(as_completed(futs), 1):
            g = futs[f]
            try:
                m = f.result()
                metas.append(m)
                log.info("[%d/%d] %s %s@%s kalshi=%s pm=%s", i, len(games), g["local_date"], g["away"]["abbr"],
                         g["home"]["abbr"], "Y" if m.get("kalshi") else "-", "Y" if m.get("polymarket") else "-")
            except Exception:
                log.error("game %s failed: %s", g["espn_id"], traceback.format_exc(limit=3))
    return metas
