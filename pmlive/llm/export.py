"""Turn aligned in-game rows into chat-format JSONL for LLM fine-tuning.

Each example is a snapshot of a live game written as text: pregame line,
score/clock, scoring runs, the last few play descriptions (the part an LLM
can read and a GBM can't: injuries, ejections, fouls, lineup notes), and the
market quotes as of t_dec. The model answers with one probability:
    <p>0.63</p>

Files (split by date: train < val < test, never by row):
  <league>_<split>_sft.jsonl   {"messages": [...system, user, assistant]}
      assistant target = Kalshi mid 5 minutes later (a lower-noise label
      than the 0/1 result; it teaches format + calibration).
  <league>_<split>_rl.jsonl    {"prompt": [...system, user], "home_win", "market_p", "future_p", ...}
      for GRPO with a proper-scoring-rule reward on the real outcome.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from ..dataset import DATA_DIR, load
from ..leagues import League

log = logging.getLogger("pmlive.llm")

SYSTEM = ("You are a live sports-trading analyst. Given the current state of a game and the market, "
          "estimate the probability that the HOME team wins. Think about what the market may be missing, "
          "but remember markets are usually right. End your answer with <p>PROBABILITY</p>, "
          "e.g. <p>0.63</p>.")


def _clock(league: League, period, clock) -> str:
    per = int(period)
    if per > league.reg_periods:
        name = f"OT{per - league.reg_periods}" if per - league.reg_periods > 1 else "OT"
    elif league.reg_periods == 4:
        name = f"Q{per}"
    elif league.reg_periods == 2:
        name = f"H{per}"
    else:
        name = f"P{per}"
    m, s = divmod(int(round(clock)), 60)
    return f"{name} {m}:{s:02d}"


def _pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:.1f}%"


def render(league: League, r, recent: list[str], with_espn_wp: bool = True) -> str:
    h, a = r.home, r.away
    lines = [f"{league.key.upper()} live, {r.date}. Away {a} @ Home {h}."]
    pre = []
    if not pd.isna(r.pre_home_prob):
        pre.append(f"{h} win prob {_pct(r.pre_home_prob)}")
    if not pd.isna(r.pre_spread_home):
        pre.append(f"spread {h} {r.pre_spread_home:+g}")
    if not pd.isna(r.pre_total):
        pre.append(f"total {r.pre_total:g}")
    if pre:
        lines.append("Pregame: " + ", ".join(pre) + ".")
    lines.append(f"Now: {_clock(league, r.period, r.clock)} left in period. Score {a} {int(r.away_score)} - "
                 f"{h} {int(r.home_score)} ({h} {int(r.score_diff):+d}).")
    lines.append(f"Scoring last 2 min: {h} {int(r.home_pts_120)}-{int(r.away_pts_120)} {a}; "
                 f"last 5 min: {h} {int(r.home_pts_300)}-{int(r.away_pts_300)} {a}.")
    if recent:
        lines.append("Recent plays (oldest first):")
        lines += [f"- {t}" for t in recent]
    mk = []
    if not pd.isna(r.k_bid):
        k = f"Kalshi {h} bid {r.k_bid:.2f} / ask {r.k_ask:.2f}"
        if not pd.isna(r.k_ret_300):
            k += f" (5-min change {r.k_ret_300:+.2f})"
        mk.append(k)
    if not pd.isna(r.pm_px):
        mk.append(f"Polymarket {h} last {r.pm_px:.3f}")
    if with_espn_wp and not pd.isna(r.espn_home_wp):
        mk.append(f"ESPN model {h} {_pct(r.espn_home_wp)}")
    if mk:
        lines.append("Markets now: " + "; ".join(mk) + ".")
    lines.append(f"Question: probability that {h} (home) wins?")
    return "\n".join(lines)


def export(league: League, every: int = 8, n_recent: int = 5, splits=(0.7, 0.85)) -> str:
    df = load(league)
    df = df.dropna(subset=["home_win", "k_mid"]).sort_values(["espn_id", "ts"])
    if "season_type" in df:
        df = df[df["season_type"] != 1]  # no preseason
    # sparse sampling: rows of one game are nearly duplicates
    df = df[df.groupby("espn_id").cumcount() % every == 0]
    dates = sorted(df["date"].astype(str).unique())
    cut1, cut2 = dates[int(len(dates) * splits[0])], dates[int(len(dates) * splits[1])]
    out_dir = DATA_DIR / "llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    counts = {}
    for split in ("train", "val", "test"):
        for kind in ("sft", "rl"):
            files[(split, kind)] = open(out_dir / f"{league.key}_{split}_{kind}.jsonl", "w")
    plays_cache: dict[str, pd.DataFrame] = {}
    for r in df.itertuples(index=False):
        d = str(r.date)
        split = "train" if d < cut1 else ("val" if d < cut2 else "test")
        if r.espn_id not in plays_cache:
            plays_cache.clear()
            p = pd.read_parquet(DATA_DIR / "games" / league.key / r.espn_id / "plays.parquet",
                                columns=["ts", "period", "clock", "text"])
            plays_cache[r.espn_id] = p
        p = plays_cache[r.espn_id]
        prev = p[p["ts"] <= r.ts].tail(n_recent)
        recent = [f"{_clock(league, q.period, q.clock)} {q.text}" for q in prev.itertuples() if isinstance(q.text, str)]
        user = render(league, r, recent)
        future = r.k_mid_p300 if not pd.isna(r.k_mid_p300) else r.k_mid
        target = float(np.clip(round(future, 2), 0.01, 0.99))
        files[(split, "sft")].write(json.dumps({"messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
            {"role": "assistant", "content": f"<p>{target:.2f}</p>"}]}) + "\n")
        files[(split, "rl")].write(json.dumps({
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
            "home_win": float(r.home_win), "market_p": float(r.k_mid), "future_p": float(future),
            "k_bid": float(r.k_bid), "k_ask": float(r.k_ask),
            "espn_id": r.espn_id, "ts": str(r.ts), "date": d}) + "\n")
        counts[split] = counts.get(split, 0) + 1
    for f in files.values():
        f.close()
    return (f"wrote {out_dir}/{league.key}_{{train,val,test}}_{{sft,rl}}.jsonl  "
            f"rows {counts}  (train < {cut1} <= val < {cut2} <= test)")
