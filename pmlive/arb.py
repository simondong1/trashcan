"""Arbitrage between Kalshi and Polymarket on the same game.

A locked arb: buy "home wins" on one venue and "away wins" on the other for
a total all-in cost below $1. Exactly one leg pays $1.

Things that can still break a "risk-free" arb, and that you must check by
hand before sizing up:
  * resolution rules differ (postponement, forfeits, overtime/ties in
    football, which source settles the market)
  * one leg fills and the other moves before you get the second fill
  * capital is locked until settlement on two venues (USD vs USDC)
  * Polymarket access rules depend on where you are
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .collectors import espn, kalshi, polymarket
from .fees import kalshi_fee, polymarket_fee
from .leagues import League
from .match import KalshiIndex, assign_kalshi_markets, find_polymarket


def historical_scan(df: pd.DataFrame, pm_half_spread: float = 0.005) -> pd.DataFrame:
    """Approximate cross-venue edges on the aligned dataset.

    Kalshi side uses minute-candle bid/ask; Polymarket only has last trade
    price historically, so we assume a half-spread around it. This overstates
    real opportunities (stale quotes, no depth): use it to find *where to look*
    and then confirm with `record`ed order books.
    """
    d = df[["espn_id", "ts", "sec_left", "k_bid", "k_ask", "pm_px"]].dropna().copy()
    pm_bid = d["pm_px"] - pm_half_spread
    pm_ask = d["pm_px"] + pm_half_spread
    # A: home on Kalshi (ask) + away on Polymarket (= sell home at pm_bid)
    cost_a = d["k_ask"] + kalshi_fee(d["k_ask"]) + (1 - pm_bid) + polymarket_fee(1 - pm_bid)
    # B: home on Polymarket (ask) + away on Kalshi (= 1 - k_bid)
    cost_b = pm_ask + polymarket_fee(pm_ask) + (1 - d["k_bid"]) + kalshi_fee(1 - d["k_bid"])
    d["edge_a"] = 1 - cost_a
    d["edge_b"] = 1 - cost_b
    d["edge"] = np.fmax(d["edge_a"], d["edge_b"])
    d["gap"] = d["pm_px"] - (d["k_bid"] + d["k_ask"]) / 2
    return d


def summarize_scan(s: pd.DataFrame) -> str:
    if s.empty:
        return "no overlapping Kalshi/Polymarket rows"
    g = s.groupby("espn_id")["edge"].max()
    lines = [
        f"rows={len(s)} games={s['espn_id'].nunique()}",
        f"|PM - Kalshi mid| median={s['gap'].abs().median():.4f}  p90={s['gap'].abs().quantile(.9):.4f}  p99={s['gap'].abs().quantile(.99):.4f}",
        f"rows with edge>0 after fees: {(s['edge'] > 0).mean():.2%}; >1c: {(s['edge'] > 0.01).mean():.2%}",
        f"games with any edge>1c: {(g > 0.01).mean():.1%}",
    ]
    by_time = s.assign(bucket=pd.cut(s["sec_left"], [-1, 120, 600, 1440, 2880, 1e9],
                                     labels=["<2m", "2-10m", "10-24m", "24-48m", "OT/other"]))
    t = by_time.groupby("bucket", observed=True).agg(gap_abs=("gap", lambda x: x.abs().mean()),
                                                     edge_pos=("edge", lambda x: (x > 0).mean()))
    lines.append("by time left:\n" + t.round(4).to_string())
    return "\n".join(lines)


def _best(levels, default):
    return levels[0][0] if levels else default


def _qty(levels):
    return levels[0][1] if levels else 0.0


def live_scan(league: League, min_edge: float = 0.0, day: date | None = None) -> pd.DataFrame:
    day = day or date.today()
    games = [g for g in espn.scoreboard(league, day) if not g["completed"]]
    kidx = KalshiIndex(league)
    rows = []
    for g in games:
        ev = kidx.find(g)
        pmf = find_polymarket(league, g)
        if not ev or not pmf:
            continue
        mk, _ = kalshi.event_markets(ev["event_ticker"])
        sides = assign_kalshi_markets(g, mk)
        if len(sides) != 2:
            continue
        kh, ka = kalshi.orderbook(sides["home"]["ticker"]), kalshi.orderbook(sides["away"]["ticker"])
        _, _, info = pmf
        ph, pa = polymarket.book(info["tokens"]["home"]), polymarket.book(info["tokens"]["away"])
        # Best executable price to buy "home wins" / "away wins" on each venue
        k_home_ask = min(_best(kh["yes_asks"], 1.0), 1 - _best(ka["yes_bids"], 0.0))
        k_away_ask = min(_best(ka["yes_asks"], 1.0), 1 - _best(kh["yes_bids"], 0.0))
        p_home_ask = min(_best(ph["asks"], 1.0), 1 - _best(pa["bids"], 0.0))
        p_away_ask = min(_best(pa["asks"], 1.0), 1 - _best(ph["bids"], 0.0))
        for leg, (h_venue, h_px, a_venue, a_px) in {
            "K_home+PM_away": ("kalshi", k_home_ask, "pm", p_away_ask),
            "PM_home+K_away": ("pm", p_home_ask, "kalshi", k_away_ask),
            "K_home+K_away": ("kalshi", k_home_ask, "kalshi", k_away_ask),
            "PM_home+PM_away": ("pm", p_home_ask, "pm", p_away_ask),
        }.items():
            fee = lambda v, p: float(kalshi_fee(p) if v == "kalshi" else polymarket_fee(p))
            cost = h_px + a_px + fee(h_venue, h_px) + fee(a_venue, a_px)
            rows.append({"game": f"{g['away']['abbr']}@{g['home']['abbr']}", "status": g["status"], "legs": leg,
                         "home_px": h_px, "away_px": a_px, "cost_all_in": round(cost, 4), "edge": round(1 - cost, 4)})
    out = pd.DataFrame(rows)
    if out.empty:
        print("no games matched on both venues right now")
        return out
    out = out.sort_values("edge", ascending=False)
    print(out[out["edge"] >= min_edge].to_string(index=False) if (out["edge"] >= min_edge).any()
          else "no arb above min_edge; tightest:\n" + out.head(8).to_string(index=False))
    return out
