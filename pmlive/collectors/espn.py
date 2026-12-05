"""ESPN public site API: schedules, play-by-play with wall-clock times, ESPN's
own in-game win probability, and pregame sportsbook lines.

The `wallclock` on each play is when the play happened, not when a feed
would have delivered it to you. Treat it as the earliest possible time you
could know about the play and add a feed latency on top (see dataset.py).
"""
from __future__ import annotations

import re
from datetime import date, datetime

import numpy as np
import pandas as pd

from ..http import client
from ..leagues import League

BASE = "https://site.api.espn.com/apis/site/v2/sports"


def _team(c: dict) -> dict:
    t = c["team"]
    return {
        "id": str(t["id"]),
        "abbr": t.get("abbreviation", ""),
        "location": t.get("location", ""),
        "name": t.get("name", ""),
        "display": t.get("displayName", ""),
        "short": t.get("shortDisplayName", ""),
        "score": _num(c.get("score")),
        "winner": c.get("winner"),
    }


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def scoreboard(league: League, day: date) -> list[dict]:
    params = {"dates": day.strftime("%Y%m%d"), "limit": 500}
    if league.espn_groups:
        params["groups"] = league.espn_groups
    # Past days never change once all games are final; still don't cache
    # today's board.
    cache = day < date.today()
    d = client().get(f"{BASE}/{league.espn_path}/scoreboard", params, cache=cache) or {}
    out = []
    for e in d.get("events", []):
        comp = e["competitions"][0]
        teams = {c["homeAway"]: _team(c) for c in comp["competitors"]}
        if "home" not in teams or "away" not in teams:
            continue
        st = e["status"]["type"]
        out.append({
            "espn_id": str(e["id"]),
            "league": league.key,
            "local_date": day.isoformat(),
            "start_time": e["date"],
            "completed": bool(st.get("completed")),
            "status": st.get("name"),
            "neutral_site": bool(comp.get("neutralSite")),
            # 1 = preseason, 2 = regular season, 3 = postseason
            "season_type": (e.get("season") or {}).get("type"),
            "home": teams["home"],
            "away": teams["away"],
        })
    return out


def summary(league: League, espn_id: str, final: bool = True) -> dict | None:
    return client().get(f"{BASE}/{league.espn_path}/summary", {"event": espn_id}, cache=final)


_CLOCK = re.compile(r"^(?:(\d+):)?(\d+(?:\.\d+)?)$")


def clock_to_secs(s: str | None) -> float:
    if not s:
        return np.nan
    m = _CLOCK.match(s.strip())
    if not m:
        return np.nan
    return float(m.group(1) or 0) * 60 + float(m.group(2))


def _iter_plays(summ: dict):
    if summ.get("plays"):
        yield from summ["plays"]
        return
    # Football: plays are nested in drives.
    drives = (summ.get("drives") or {}).get("previous") or []
    for dr in drives:
        for p in dr.get("plays", []):
            p = dict(p)
            p["_drive_team"] = ((dr.get("team") or {}).get("id"))
            yield p


def plays_frame(league: League, summ: dict) -> pd.DataFrame:
    """One row per play: game state after the play, with wall-clock time."""
    wp = {str(w.get("playId")): w.get("homeWinPercentage") for w in summ.get("winprobability", []) or []}
    rows = []
    for p in _iter_plays(summ):
        start = p.get("start") or {}
        per = (p.get("period") or {}).get("number")
        rows.append({
            "play_id": str(p.get("id")),
            "seq": _num(p.get("sequenceNumber")),
            "wallclock": p.get("wallclock"),
            "period": per,
            "clock": clock_to_secs((p.get("clock") or {}).get("displayValue")),
            "home_score": _num(p.get("homeScore")),
            "away_score": _num(p.get("awayScore")),
            "scoring_play": bool(p.get("scoringPlay")),
            "score_value": _num(p.get("scoreValue")) or 0.0,
            "team_id": str((p.get("team") or {}).get("id") or start.get("team", {}).get("id") or p.get("_drive_team") or ""),
            "type": (p.get("type") or {}).get("text"),
            "text": p.get("text"),
            # football situation (NaN elsewhere)
            "down": _num(start.get("down")),
            "distance": _num(start.get("distance")),
            "yards_to_endzone": _num(start.get("yardsToEndzone")),
            "poss_team_id": str((start.get("team") or {}).get("id") or ""),
            "espn_home_wp": wp.get(str(p.get("id"))),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["wallclock"], utc=True, errors="coerce")
    if df["ts"].notna().any():
        df = df.dropna(subset=["ts"]).sort_values(["ts", "seq"], kind="stable").reset_index(drop=True)
    else:  # older seasons have no wall-clock; game state is still usable for fair-value training
        df = df.sort_values("seq", kind="stable").reset_index(drop=True)
    for c in ("home_score", "away_score"):
        df[c] = df[c].ffill().fillna(0)
    df["sec_left"] = [secs_left(league, p, c) for p, c in zip(df["period"], df["clock"])]
    df["is_ot"] = df["period"] > league.reg_periods
    return df


def secs_left(league: League, period, clock) -> float:
    """Seconds left in regulation; in overtime, seconds left in the OT period."""
    if league.period_secs == 0 or period is None or pd.isna(period) or pd.isna(clock):
        return np.nan
    period = int(period)
    if period <= league.reg_periods:
        return (league.reg_periods - period) * league.period_secs + clock
    return clock


def _american_to_prob(ml) -> float | None:
    ml = _num(ml)
    if ml is None or ml == 0:
        return None
    return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)


def pregame_lines(summ: dict) -> dict:
    """Vig-free pregame home win prob plus spread/total from ESPN pickcenter."""
    out = {"pre_home_prob": None, "pre_spread_home": None, "pre_total": None, "pre_provider": None}
    for pc in summ.get("pickcenter", []) or []:
        h = _american_to_prob((pc.get("homeTeamOdds") or {}).get("moneyLine"))
        a = _american_to_prob((pc.get("awayTeamOdds") or {}).get("moneyLine"))
        if h and a:
            out["pre_home_prob"] = h / (h + a)
        spread = _num(pc.get("spread"))
        if spread is not None:
            # ESPN "spread" is from the home team's perspective (negative = home favoured)
            out["pre_spread_home"] = spread
        out["pre_total"] = _num(pc.get("overUnder"))
        out["pre_provider"] = (pc.get("provider") or {}).get("name")
        if out["pre_home_prob"] is not None:
            break
    return out


def parse_ts(s: str) -> datetime:
    return pd.Timestamp(s).tz_convert("UTC").to_pydatetime()
