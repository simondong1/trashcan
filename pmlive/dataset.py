"""Align play-by-play game state with market prices.

One row per play (last play per wall-clock second). For each row:

  t        = play wall-clock time (when it happened on the court)
  t_dec    = t + latency  (when *you* could plausibly act: feed delay +
             compute). Every market feature is taken as-of t_dec or
             earlier. Using prices from before t_dec as features and prices
             after t_dec as labels is what keeps this free of look-ahead.

Price conventions: everything is P(home team wins), in dollars (0..1).
  k_*   Kalshi (home-team market, combined with the away-team market so
        that the best home bid = max(home_bid, 1 - away_ask), etc.)
  pm_*  Polymarket moneyline (last trade / price history)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .http import DATA_DIR
from .leagues import League

log = logging.getLogger("pmlive.dataset")

HORIZONS = (60, 300)  # seconds ahead for price-drift labels


def _read(p: Path) -> pd.DataFrame | None:
    return pd.read_parquet(p) if p.exists() else None


def _asof(left: pd.DataFrame, right: pd.DataFrame | None, on_left: str, cols: dict[str, str],
          offset_s: float = 0.0) -> pd.DataFrame:
    """Backward as-of join of right[cols] onto left at left[on_left] + offset."""
    if right is None or right.empty:
        for v in cols.values():
            left[v] = np.nan
        return left
    key = "_k"
    lt = left[[on_left]].copy()
    lt[key] = lt[on_left] + pd.Timedelta(seconds=offset_s)
    lt["_i"] = np.arange(len(lt))
    lt = lt.sort_values(key)
    r = right.sort_values("ts")[["ts", *cols]].rename(columns={"ts": key, **cols})
    lt[key] = lt[key].astype("datetime64[ns, UTC]")
    r[key] = r[key].astype("datetime64[ns, UTC]")
    m = pd.merge_asof(lt, r, on=key, direction="backward").sort_values("_i")
    for v in cols.values():
        left[v] = m[v].to_numpy()
    return left


def _elapsed(league: League, period, clock):
    per = np.asarray(period, dtype=float)
    clk = np.asarray(clock, dtype=float)
    reg = league.reg_periods * league.period_secs
    in_reg = per <= league.reg_periods
    e_reg = (per - 1) * league.period_secs + (league.period_secs - clk)
    e_ot = reg + (per - league.reg_periods - 1) * league.ot_secs + (league.ot_secs - clk)
    return np.where(in_reg, e_reg, e_ot)


def _points_in_window(elapsed: np.ndarray, pts: np.ndarray, window: float) -> np.ndarray:
    """Points scored in the last `window` seconds of game time (inclusive)."""
    cum = np.cumsum(pts)
    idx = np.searchsorted(elapsed, elapsed - window, side="left")
    before = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0.0)
    return cum - before


FRESH_S = 60.0  # a trade-implied quote older than this is considered stale
TICK = 0.01


def _k_quotes(df: pd.DataFrame, ktr, kh, ka, offset_s: float, sfx: str) -> pd.DataFrame:
    """Best estimate of Kalshi home bid/ask at t_dec + offset.

    Minute candles give bid/ask only at each minute's close (up to 60s
    stale). Trades are second-level and carry the taker side: a taker buying
    home lifted the ask, a taker selling home hit the bid. So the latest
    taker-buy price is the latest observed ask, the latest taker-sell price
    the latest bid. We use those when fresh and fall back to candles.
    """
    tmp = df[["t_dec"]].copy()
    tmp = _asof(tmp, kh, "t_dec", {"bid": "hb", "ask": "ha"}, offset_s)
    tmp = _asof(tmp, ka, "t_dec", {"bid": "ab", "ask": "aa"}, offset_s)
    cbid = np.fmax(tmp["hb"], 1 - tmp["aa"]).to_numpy(float)
    cask = np.fmin(tmp["ha"], 1 - tmp["ab"]).to_numpy(float)
    bid, ask, fresh = cbid, cask, np.zeros(len(df), bool)
    if ktr is not None and len(ktr):
        now = tmp["t_dec"] + pd.Timedelta(seconds=offset_s)
        tmp = _asof(tmp, ktr[ktr["bet_home"]], "t_dec", {"home_px": "ask_tr", "trade_ts": "ask_ts"}, offset_s)
        tmp = _asof(tmp, ktr[~ktr["bet_home"]], "t_dec", {"home_px": "bid_tr", "trade_ts": "bid_ts"}, offset_s)
        ask_ok = ((now - pd.to_datetime(tmp["ask_ts"], utc=True)).dt.total_seconds() <= FRESH_S).to_numpy()
        bid_ok = ((now - pd.to_datetime(tmp["bid_ts"], utc=True)).dt.total_seconds() <= FRESH_S).to_numpy()
        ask_tr = np.where(ask_ok, tmp["ask_tr"].to_numpy(float), np.nan)
        bid_tr = np.where(bid_ok, tmp["bid_tr"].to_numpy(float), np.nan)
        # The side that traded most recently is the current quote; the other
        # side is only moved if it is now inconsistent with it (e.g. a newer
        # sell above an older buy means the ask moved up to at least sell+tick).
        a_ts = pd.to_datetime(tmp["ask_ts"], utc=True).to_numpy()
        b_ts = pd.to_datetime(tmp["bid_ts"], utc=True).to_numpy()
        ask_newer = np.where(np.isnan(bid_tr), True, np.where(np.isnan(ask_tr), False, a_ts >= b_ts))
        t_ask = np.where(ask_newer, np.where(np.isnan(ask_tr), bid_tr + TICK, ask_tr), np.fmax(ask_tr, bid_tr + TICK))
        t_bid = np.where(ask_newer, np.fmin(bid_tr, ask_tr - TICK), np.where(np.isnan(bid_tr), ask_tr - TICK, bid_tr))
        fresh = ask_ok | bid_ok
        ask = np.where(fresh, t_ask, cask)
        bid = np.where(fresh, t_bid, cbid)
    df[f"k_cbid{sfx}"] = cbid
    df[f"k_cask{sfx}"] = cask
    df[f"k_bid{sfx}"] = np.clip(bid, 0, 1)
    df[f"k_ask{sfx}"] = np.clip(ask, 0, 1)
    df[f"k_mid{sfx}"] = (df[f"k_bid{sfx}"] + df[f"k_ask{sfx}"]) / 2
    df[f"k_fresh{sfx}"] = fresh
    return df


def game_rows(league: League, gdir: Path, latency_s: float) -> pd.DataFrame | None:
    meta = json.loads((gdir / "meta.json").read_text())
    if meta.get("home_win") is None or meta.get("skip"):
        return None
    plays = _read(gdir / "plays.parquet")
    if plays is None or plays.empty:
        return None
    kh = _read(gdir / "kalshi_home_candles.parquet")
    ka = _read(gdir / "kalshi_away_candles.parquet")
    kth = _read(gdir / "kalshi_home_trades.parquet")
    kta = _read(gdir / "kalshi_away_trades.parquet")
    ph = _read(gdir / "pm_home_prices.parquet")
    pt = _read(gdir / "pm_trades.parquet")
    # Cross-check each venue's settlement against ESPN's result; a mismatch
    # means a bad game match (or flipped sides) and that venue is dropped.
    hw = float(meta["home_win"])
    kres = (meta.get("kalshi") or {}).get("results") or {}
    if kres.get("home") in ("yes", "no") and (kres["home"] == "yes") != (hw == 1.0):
        log.warning("%s: Kalshi settlement disagrees with ESPN; dropping Kalshi", meta["espn_id"])
        kh = ka = kth = kta = None
    if ph is not None and not ph.empty and abs(ph["price"].iloc[-1] - hw) > 0.5:
        log.warning("%s: Polymarket final price disagrees with ESPN; dropping Polymarket", meta["espn_id"])
        ph = pt = None
    if kh is None and ph is None:
        return None

    df = game_state(league, plays, meta)
    if df is None:
        return None

    df["t_dec"] = df["ts"] + pd.Timedelta(seconds=latency_s)

    # ---- Kalshi: minute candles (bid/ask) + last trade (second resolution)
    def k_prep(c):
        if c is None or c.empty:
            return None
        c = c.copy()
        # After settlement (or before listing) the book is empty: bid 0 / ask 1.
        empty = (c["bid"].fillna(0) <= 0) & (c["ask"].fillna(1) >= 1)
        c.loc[empty, ["bid", "ask"]] = np.nan
        return c

    kh, ka = k_prep(kh), k_prep(ka)

    ktr = None
    parts = []
    if kth is not None and not kth.empty:
        x = kth.copy(); x["home_px"] = x["yes_price"]; x["bet_home"] = x["taker_side"] == "yes"; parts.append(x)
    if kta is not None and not kta.empty:
        x = kta.copy(); x["home_px"] = 1 - x["yes_price"]; x["bet_home"] = x["taker_side"] == "no"; parts.append(x)
    if parts:
        ktr = pd.concat(parts).sort_values("ts").reset_index(drop=True)
        ktr["trade_ts"] = ktr["ts"]
        ktr["signed"] = np.where(ktr["bet_home"], 1.0, -1.0) * ktr["count"]
        ktr["cum_vol"] = ktr["count"].cumsum()
        ktr["cum_signed"] = ktr["signed"].cumsum()

    df = _k_quotes(df, ktr, kh, ka, 0.0, "")
    df = _asof(df, ktr, "t_dec", {"home_px": "k_last", "cum_vol": "_kv", "cum_signed": "_ks"})
    for lag in (60, 300):
        df = _asof(df, ktr, "t_dec", {"home_px": f"k_last_m{lag}", "cum_vol": f"_kv{lag}", "cum_signed": f"_ks{lag}"},
                   offset_s=-lag)
        df[f"k_ret_{lag}"] = df["k_last"] - df[f"k_last_m{lag}"]
        df[f"k_vol_{lag}"] = (df["_kv"] - df[f"_kv{lag}"].fillna(0))
        df[f"k_imb_{lag}"] = (df["_ks"] - df[f"_ks{lag}"].fillna(0)) / df[f"k_vol_{lag}"].replace(0, np.nan)

    # ---- Polymarket
    df = _asof(df, ph, "t_dec", {"price": "pm_hist"})
    if pt is not None and not pt.empty:
        pt = pt.copy()
        pt["signed"] = np.where(pt["bet_home"], 1.0, -1.0) * pt["size"]
        pt["cum_signed"] = pt["signed"].cumsum()
        pt["cum_vol"] = pt["size"].cumsum()
        pt["n_wallets"] = (~pt["wallet"].duplicated()).cumsum()
    df = _asof(df, pt, "t_dec", {"home_price": "pm_last", "cum_vol": "_pv", "cum_signed": "_ps"})
    df = _asof(df, pt, "t_dec", {"cum_vol": "_pv300", "cum_signed": "_ps300"}, offset_s=-300)
    df["pm_vol_300"] = df["_pv"] - df["_pv300"].fillna(0)
    df["pm_imb_300"] = (df["_ps"] - df["_ps300"].fillna(0)) / df["pm_vol_300"].replace(0, np.nan)
    df["pm_px"] = df["pm_last"].fillna(df["pm_hist"])

    # ---- labels: future prices (for drift / mean-reversion models)
    for h in HORIZONS:
        df = _asof(df, ktr, "t_dec", {"home_px": f"k_last_p{h}"}, offset_s=h)
        df = _k_quotes(df, ktr, kh, ka, float(h), f"_p{h}")
        df = _asof(df, pt, "t_dec", {"home_price": f"pm_px_p{h}"}, offset_s=h)
    # Past the final whistle the "future price" is the settlement value.
    end_ts = plays["ts"].max()
    for h in HORIZONS:
        done = (df["t_dec"] + pd.Timedelta(seconds=h)) >= end_ts
        for c in (f"k_last_p{h}", f"k_mid_p{h}", f"k_bid_p{h}", f"k_ask_p{h}", f"pm_px_p{h}"):
            df.loc[done, c] = float(meta["home_win"])
    df["home_win"] = float(meta["home_win"])
    df["espn_id"] = meta["espn_id"]
    df["date"] = meta["local_date"]
    df["home"] = meta["home"]["abbr"]
    df["away"] = meta["away"]["abbr"]
    df = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    return df


def game_state(league: League, plays: pd.DataFrame, meta: dict) -> pd.DataFrame | None:
    """Game-state features after each play (last play per wall-clock second;
    per play when the game has no wall-clock)."""
    key = "ts" if plays["ts"].notna().any() else "seq"
    plays = plays[plays[key].notna()]
    df = plays.sort_values([key, "seq"]).groupby(key, as_index=False).last()
    df = df[df["period"].notna() & df["clock"].notna()].reset_index(drop=True)
    if df.empty:
        return None
    df["score_diff"] = df["home_score"] - df["away_score"]
    df["total_pts"] = df["home_score"] + df["away_score"]
    df["elapsed"] = _elapsed(league, df["period"], df["clock"])
    reg_total = league.reg_periods * league.period_secs
    df["frac_left"] = np.clip(df["sec_left"] / reg_total, 0, 1)
    df.loc[df["is_ot"], "frac_left"] = 0.0
    # scoring runs in game time
    full = plays[plays["period"].notna() & plays["clock"].notna()].copy()
    full["elapsed"] = _elapsed(league, full["period"], full["clock"])
    full = full.sort_values(["elapsed", "seq"])
    dh = full["home_score"].diff().clip(lower=0).fillna(0).to_numpy()
    da = full["away_score"].diff().clip(lower=0).fillna(0).to_numpy()
    el = full["elapsed"].to_numpy()
    for w in (120, 300):
        full[f"home_pts_{w}"] = _points_in_window(el, dh, w)
        full[f"away_pts_{w}"] = _points_in_window(el, da, w)
    run_cols = [f"{s}_pts_{w}" for w in (120, 300) for s in ("home", "away")]
    df = df.merge(full.groupby(key, as_index=False)[run_cols].last(), on=key, how="left")
    for w in (120, 300):
        df[f"run_{w}"] = df[f"home_pts_{w}"] - df[f"away_pts_{w}"]
    for k in ("pre_home_prob", "pre_spread_home", "pre_total"):
        v = meta.get(k)
        df[k] = v if v is not None else np.nan
    df["home_win"] = float(meta["home_win"])
    df["espn_id"] = meta["espn_id"]
    df["date"] = meta["local_date"]
    df["season_type"] = meta.get("season_type")
    return df


def state_frame(league: League) -> pd.DataFrame:
    """Game-state rows for every collected game, with or without markets.
    This is the training set for the fair-value model."""
    out = DATA_DIR / "processed" / f"{league.key}_state.parquet"
    frames = []
    for gdir in sorted((DATA_DIR / "games" / league.key).glob("*")):
        mp, pp = gdir / "meta.json", gdir / "plays.parquet"
        if not (mp.exists() and pp.exists()):
            continue
        meta = json.loads(mp.read_text())
        if meta.get("home_win") is None:
            continue
        st = game_state(league, pd.read_parquet(pp), meta)
        if st is not None:
            frames.append(st.drop(columns=[c for c in ("text", "wallclock") if c in st]))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("wrote %s (%d rows, %d games)", out, len(df), df["espn_id"].nunique() if len(df) else 0)
    return df


def build(league: League, latency_s: float = 15.0) -> pd.DataFrame:
    root = DATA_DIR / "games" / league.key
    frames = []
    for gdir in sorted(p for p in root.glob("*") if (p / "meta.json").exists()):
        try:
            r = game_rows(league, gdir, latency_s)
            if r is not None and len(r):
                frames.append(r)
        except Exception as e:
            log.warning("skip %s: %r", gdir.name, e)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    out = DATA_DIR / "processed" / f"{league.key}_inplay.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [c for c in df.columns if c not in ("text", "wallclock")]
    df[keep].to_parquet(out, index=False)
    log.info("wrote %s (%d rows, %d games)", out, len(df), df["espn_id"].nunique())
    return df


def load(league: League) -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "processed" / f"{league.key}_inplay.parquet")
