"""Per-league configuration: where each venue keeps the game-winner markets."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class League:
    key: str
    espn_path: str           # site.api.espn.com/apis/site/v2/sports/<espn_path>
    espn_groups: str | None  # scoreboard "groups" param (college: all D1 / FBS)
    kalshi_series: str       # Kalshi series ticker for game-winner markets
    pm_tag_id: int           # Polymarket gamma tag id for the league
    pm_sport: str            # Polymarket slug prefix, e.g. "nba"
    reg_periods: int
    period_secs: int
    ot_secs: int
    can_tie: bool = False


LEAGUES: dict[str, League] = {
    "nba": League("nba", "basketball/nba", None, "KXNBAGAME", 745, "nba", 4, 720, 300),
    "wnba": League("wnba", "basketball/wnba", None, "KXWNBAGAME", 100254, "wnba", 4, 600, 300),
    "cbb": League("cbb", "basketball/mens-college-basketball", "50", "KXNCAAMBGAME", 101178, "cbb", 2, 1200, 300),
    "nfl": League("nfl", "football/nfl", None, "KXNFLGAME", 450, "nfl", 4, 900, 600, can_tie=True),
    "cfb": League("cfb", "football/college-football", "80", "KXNCAAFGAME", 100351, "cfb", 4, 900, 0),
    "nhl": League("nhl", "hockey/nhl", None, "KXNHLGAME", 899, "nhl", 3, 1200, 300),
    "mlb": League("mlb", "baseball/mlb", None, "KXMLBGAME", 100381, "mlb", 9, 0, 0),
}


def get(key: str) -> League:
    try:
        return LEAGUES[key]
    except KeyError:
        raise SystemExit(f"unknown league {key!r}; choose from {sorted(LEAGUES)}")
