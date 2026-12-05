"""Offline unit tests for the pieces that are easy to get subtly wrong."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from pmlive import leagues
from pmlive.collectors import espn, kalshi
from pmlive.dataset import _elapsed, _k_quotes, _points_in_window
from pmlive.fees import kalshi_fee, polymarket_fee
from pmlive.match import assign_kalshi_markets, pair_score, sim

NBA = leagues.get("nba")


def team(abbr, location, name):
    return {"id": abbr, "abbr": abbr, "location": location, "name": name,
            "display": f"{location} {name}", "short": name}


def test_clock_and_time_left():
    assert espn.clock_to_secs("5:54") == 354
    assert espn.clock_to_secs("45.2") == pytest.approx(45.2)
    assert np.isnan(espn.clock_to_secs(""))
    assert espn.secs_left(NBA, 1, 720) == 2880
    assert espn.secs_left(NBA, 4, 30) == 30
    assert espn.secs_left(NBA, 5, 200) == 200  # OT: seconds left in OT
    assert list(_elapsed(NBA, [1, 4, 5], [720, 0, 300])) == [0, 2880, 2880]


def test_points_in_window():
    el = np.array([0, 50, 100, 200, 400], float)
    pts = np.array([0, 2, 3, 2, 1], float)
    assert list(_points_in_window(el, pts, 120)) == [0, 2, 5, 5, 1]


def test_american_odds_vig_free():
    out = espn.pregame_lines({"pickcenter": [{"homeTeamOdds": {"moneyLine": -150},
                                              "awayTeamOdds": {"moneyLine": 130}, "spread": -3.5}]})
    assert 0.55 < out["pre_home_prob"] < 0.6
    assert out["pre_spread_home"] == -3.5


def test_fees_match_published_tables():
    # Polymarket sports: 100 shares at $0.50 -> $1.25
    assert 100 * float(polymarket_fee(0.5)) == pytest.approx(1.25)
    assert 100 * float(polymarket_fee(0.9)) == pytest.approx(0.45)
    assert float(kalshi_fee(0.5)) == pytest.approx(0.0175)


def test_kalshi_event_date():
    assert kalshi.event_date("KXNBAGAME-26DEC04SASDAL") == date(2026, 12, 4)


def test_team_matching():
    lal, lac, den = team("LAL", "Los Angeles", "Lakers"), team("LAC", "LA", "Clippers"), team("DEN", "Denver", "Nuggets")
    assert sim(den, "Denver") == 1.0
    assert sim(lal, "Lakers") == 1.0
    g = {"home": den, "away": lal}
    assert pair_score(g, "Los Angeles L", "Denver") >= 1.8
    assert pair_score(g, "Phoenix", "Houston") < 1.5
    # name-only (Polymarket style) must not cross-match other teams
    assert sim(team("POR", "Portland", "Trail Blazers"), "Rockets") < 0.6
    mk = [{"ticker": "X-DEN", "yes_sub_title": "Denver", "no_sub_title": "Denver"},
          {"ticker": "X-LAL", "yes_sub_title": "Los Angeles L", "no_sub_title": "Los Angeles L"}]
    s = assign_kalshi_markets(g, mk)
    assert s["home"]["ticker"] == "X-DEN" and s["away"]["ticker"] == "X-LAL"


def test_trade_reconstructed_quotes():
    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    df = pd.DataFrame({"t_dec": [t0 + pd.Timedelta(seconds=s) for s in (10, 30, 200)]})
    candles = pd.DataFrame({"ts": [t0], "bid": [0.40], "ask": [0.41]})
    away = pd.DataFrame({"ts": [t0], "bid": [0.58], "ask": [0.60]})
    ktr = pd.DataFrame({"ts": [t0 + pd.Timedelta(seconds=5), t0 + pd.Timedelta(seconds=20)],
                        "home_px": [0.45, 0.47], "bet_home": [True, False]})
    ktr["trade_ts"] = ktr["ts"]
    out = _k_quotes(df.copy(), ktr, candles, away, 0.0, "")
    # t=10s: only a fresh taker buy at 0.45 -> ask 0.45, bid 0.44
    assert out.loc[0, "k_ask"] == pytest.approx(0.45) and out.loc[0, "k_bid"] == pytest.approx(0.44)
    # t=30s: a newer taker sell at 0.47 above the old ask -> ask moved to 0.48
    assert out.loc[1, "k_bid"] == pytest.approx(0.47) and out.loc[1, "k_ask"] == pytest.approx(0.48)
    # t=200s: trades stale -> fall back to candles (home 0.40/0.41 vs 1-away 0.40/0.42)
    assert not out.loc[2, "k_fresh"]
    assert out.loc[2, "k_bid"] == pytest.approx(0.40) and out.loc[2, "k_ask"] == pytest.approx(0.41)


def test_quotes_after_downward_move():
    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    df = pd.DataFrame({"t_dec": [t0 + pd.Timedelta(seconds=30)]})
    ktr = pd.DataFrame({"ts": [t0 + pd.Timedelta(seconds=5), t0 + pd.Timedelta(seconds=20)],
                        "home_px": [0.50, 0.44], "bet_home": [False, True]})  # old sell 0.50, newer buy 0.44
    ktr["trade_ts"] = ktr["ts"]
    out = _k_quotes(df.copy(), ktr, None, None, 0.0, "")
    assert out.loc[0, "k_ask"] == pytest.approx(0.44) and out.loc[0, "k_bid"] == pytest.approx(0.43)
