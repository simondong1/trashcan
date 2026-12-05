"""Match an ESPN game to the Kalshi event and Polymarket moneyline market for
the same game. Venues use different team codes ("SA" vs "SAS" vs "sas"), so
we match on names with a fuzzy score and require both teams to match."""
from __future__ import annotations

import re
from datetime import date, timedelta
from difflib import SequenceMatcher

from .collectors import kalshi, polymarket
from .leagues import League

_ALIASES = {
    "st": "state", "st.": "state", "univ": "university", "u": "university",
    "la": "los angeles", "ny": "new york", "nyc": "new york",
}


def norm(s: str) -> str:
    s = (s or "").lower().replace("&", " and ")
    s = re.sub(r"\(.*?\)", " ", s)          # "Miami (OH)" -> "miami"
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    toks = [_ALIASES.get(t, t) for t in s.split()]
    return " ".join(toks)


def team_keys(team: dict) -> list[str]:
    keys = [team.get(k, "") for k in ("display", "location", "short", "name", "abbr")]
    keys.append(f"{team.get('location', '')} {team.get('name', '')}")
    return [norm(k) for k in keys if k]


def sim(team: dict, s: str) -> float:
    s = norm(s)
    if not s:
        return 0.0
    best = 0.0
    for k in team_keys(team):
        if not k:
            continue
        if k == s:
            return 1.0
        if f" {k} " in f" {s} " or f" {s} " in f" {k} ":
            best = max(best, 0.9 if min(len(k), len(s)) >= 4 else 0.6)
        best = max(best, SequenceMatcher(None, k, s).ratio() * 0.7)
    return best


def _split_title(title: str) -> list[str]:
    title = re.sub(r"\s*winner\??\s*$", "", title or "", flags=re.I)
    parts = re.split(r"\s+(?:vs\.?|at|@)\s+", title, flags=re.I)
    return parts if len(parts) == 2 else []


def pair_score(game: dict, a: str, b: str) -> float:
    h, w = game["home"], game["away"]
    return max(sim(h, a) + sim(w, b), sim(h, b) + sim(w, a))


class KalshiIndex:
    """All events of a series, indexed by the date in the event ticker."""

    def __init__(self, league: League):
        self.league = league
        self.by_date: dict[date, list[dict]] = {}
        for e in kalshi.list_events(league.kalshi_series):
            d = kalshi.event_date(e["event_ticker"])
            if d:
                self.by_date.setdefault(d, []).append(e)

    def find(self, game: dict, min_score: float = 1.5) -> dict | None:
        day = date.fromisoformat(game["local_date"])
        best, best_s = None, min_score
        for d in (day, day - timedelta(days=1), day + timedelta(days=1)):
            for e in self.by_date.get(d, []):
                parts = _split_title(e.get("title", ""))
                if not parts:
                    continue
                s = pair_score(game, *parts) - (0.05 if d != day else 0)
                if s > best_s:
                    best, best_s = e, s
        return best


def assign_kalshi_markets(game: dict, markets: list[dict]) -> dict[str, dict]:
    """{'home': market, 'away': market} for 'X wins' markets."""
    out = {}
    for side in ("home", "away"):
        scored = [(sim(game[side], kalshi.market_side_name(m)), m) for m in markets]
        scored = [x for x in scored if x[0] >= 0.75]
        if scored:
            out[side] = max(scored, key=lambda x: x[0])[1]
    if "home" in out and "away" in out and out["home"]["ticker"] == out["away"]["ticker"]:
        return {}
    return out


def find_polymarket(league: League, game: dict) -> tuple[dict, dict, dict] | None:
    """Returns (event, moneyline_market, {'home': token_id, 'away': token_id})."""
    day = date.fromisoformat(game["local_date"])
    best = None
    for d in (day, day - timedelta(days=1), day + timedelta(days=1)):
        for e in polymarket.events_on(league, d):
            m = polymarket.moneyline(e)
            if not m:
                continue
            outs = polymarket.parse_outcomes(m)
            if len(outs) != 2:
                continue
            (n0, t0), (n1, t1) = outs
            # Note: gamma `teams[].providerId` is NOT an ESPN team id; match on names.
            s_direct = sim(game["home"], n0) + sim(game["away"], n1)
            s_swap = sim(game["home"], n1) + sim(game["away"], n0)
            s = max(s_direct, s_swap) - (0.05 if d != day else 0)
            if s >= 1.5 and (best is None or s > best[0]):
                toks = {"home": t0, "away": t1} if s_direct >= s_swap else {"home": t1, "away": t0}
                names = {"home": n0, "away": n1} if s_direct >= s_swap else {"home": n1, "away": n0}
                best = (s, e, m, toks, names)
    if not best:
        return None
    _, e, m, toks, names = best
    return e, m, {"tokens": toks, "names": names}
