"""Where do in-game traders get it wrong?

Every statistic is clustered by game: one game contributes hundreds of
correlated rows, so standard errors are computed from per-game means.
Treat any effect with |t| < 3 as noise until it holds on a later season.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .arb import historical_scan, summarize_scan
from .dataset import DATA_DIR, build, load
from .leagues import League


def clustered(x: pd.Series, groups: pd.Series) -> tuple[float, float, int]:
    """Mean of x, game-clustered standard error, number of games."""
    d = pd.DataFrame({"x": x, "g": groups}).dropna()
    if d.empty:
        return np.nan, np.nan, 0
    gm = d.groupby("g")["x"].agg(["sum", "count"])
    n = len(gm)
    mean = gm["sum"].sum() / gm["count"].sum()
    # cluster-robust SE of a mean
    resid = d["x"] - mean
    s = resid.groupby(d["g"]).sum()
    se = np.sqrt((s ** 2).sum()) / gm["count"].sum() if n > 1 else np.nan
    return mean, se, n


def _fmt(m, se, n):
    t = m / se if se and se > 0 else np.nan
    return f"{m:+.4f} (se {se:.4f}, t {t:+.1f}, games {n})"


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration(df: pd.DataFrame, price_col: str = "k_mid") -> pd.DataFrame:
    d = df[[price_col, "home_win", "espn_id", "sec_left"]].dropna()
    bins = [0, .03, .1, .2, .3, .4, .5, .6, .7, .8, .9, .97, 1.0001]
    d["bucket"] = pd.cut(d[price_col], bins, right=False)
    rows = []
    for b, g in d.groupby("bucket", observed=True):
        m, se, n = clustered(g["home_win"] - g[price_col], g["espn_id"])
        rows.append({"price_bucket": str(b), "rows": len(g), "games": n,
                     "avg_price": g[price_col].mean(), "win_rate": g["home_win"].mean(),
                     "edge_buy_home": m, "se": se})
    return pd.DataFrame(rows)


def late_favorite(df: pd.DataFrame, last_secs: int = 300) -> pd.DataFrame:
    """Strategy test for the late-game favourite-longshot bias: in the last
    `last_secs` of regulation, buy the favourite at the ask (Kalshi taker fee
    included) the first time its price enters each bucket; hold to
    settlement. Reported per season so you can see if it holds out of sample."""
    from .fees import kalshi_fee
    d = df[(df["sec_left"] <= last_secs) & ~df["is_ot"] & df["k_fresh"]].dropna(subset=["k_bid", "k_ask"]).copy()
    home_fav = d["k_mid"] >= 0.5
    d["fav_ask"] = np.where(home_fav, d["k_ask"], 1 - d["k_bid"])
    d["fav_win"] = np.where(home_fav, d["home_win"], 1 - d["home_win"])
    d["bucket"] = pd.cut(d["fav_ask"], [0.6, 0.7, 0.8, 0.9, 0.95, 0.98], right=False)
    d = d.dropna(subset=["bucket"]).sort_values("t_dec")
    first = d.groupby(["espn_id", "bucket"], observed=True).head(1).copy()
    first["pnl"] = first["fav_win"] - first["fav_ask"] - kalshi_fee(first["fav_ask"])
    first["season"] = np.where(first["date"].astype(str) < "2026-07-01", "2025-26", "2026-27")
    rows = []
    for (season, b), g in first.groupby(["season", "bucket"], observed=True):
        m, se, n = clustered(g["pnl"], g["espn_id"])
        rows.append({"season": season, "fav_ask": str(b), "trades": len(g), "avg_ask": g["fav_ask"].mean(),
                     "win_rate": g["fav_win"].mean(), "pnl_after_fee": m, "se": se, "t": m / se if se else np.nan})
    return pd.DataFrame(rows)


def overreaction(df: pd.DataFrame, run: int = 8, horizon: int = 300) -> list[str]:
    out = []
    d = df.dropna(subset=["k_mid", f"k_mid_p{horizon}"]).copy()
    d = d[(d["k_mid"] > 0.05) & (d["k_mid"] < 0.95)]  # avoid pinned prices
    d["drift"] = d[f"k_mid_p{horizon}"] - d["k_mid"]
    d["to_settle"] = d["home_win"] - d["k_mid"]
    out.append(f"unconditional {horizon}s drift: " + _fmt(*clustered(d["drift"], d["espn_id"])))
    for name, mask, sign in [(f"home run >= +{run} in last 2 min", d["run_120"] >= run, 1),
                             (f"away run >= +{run} in last 2 min", d["run_120"] <= -run, -1)]:
        g = d[mask]
        out.append(f"after {name}: drift {horizon}s " + _fmt(*clustered(sign * g["drift"], g["espn_id"]))
                   + " | hold-to-settle " + _fmt(*clustered(sign * g["to_settle"], g["espn_id"])))
    out.append("  (sign-adjusted toward the team on the run: negative = market overreacted to the run)")
    # generic short-term reversal: last 60s move vs next horizon move
    g = d.dropna(subset=["k_ret_60"])
    big = g[g["k_ret_60"].abs() >= 0.04]
    sgn = np.sign(big["k_ret_60"])
    out.append(f"after a >=4c move in 60s, next {horizon}s drift in the same direction: "
               + _fmt(*clustered(sgn * big["drift"], big["espn_id"])))
    return out


def flow(df: pd.DataFrame, horizon: int = 300) -> list[str]:
    out = []
    d = df.dropna(subset=["k_mid", f"k_mid_p{horizon}", "k_imb_300"]).copy()
    d["drift"] = d[f"k_mid_p{horizon}"] - d["k_mid"]
    for lo, hi in [(0.5, 1.01), (-1.01, -0.5)]:
        g = d[(d["k_imb_300"] >= lo) & (d["k_imb_300"] < hi)]
        side = "home" if lo > 0 else "away"
        out.append(f"Kalshi taker flow >=50% one-sided toward {side} (5 min): next drift "
                   + _fmt(*clustered(g["drift"], g["espn_id"])))
    d = df.dropna(subset=["k_mid", "pm_px", f"k_mid_p{horizon}", f"pm_px_p{horizon}"]).copy()
    d = d[(d["k_mid"] > 0.05) & (d["k_mid"] < 0.95)]
    gap = d["pm_px"] - d["k_mid"]
    big = d[gap.abs() >= 0.02]
    sg = np.sign(big["pm_px"] - big["k_mid"])
    out.append("when |PM - Kalshi| >= 2c: Kalshi moves toward PM by "
               + _fmt(*clustered(sg * (big[f"k_mid_p{horizon}"] - big["k_mid"]), big["espn_id"]))
               + "; PM moves toward Kalshi by "
               + _fmt(*clustered(-sg * (big[f"pm_px_p{horizon}"] - big["pm_px"]), big["espn_id"])))
    return out


def wallets(league: League) -> list[str]:
    """Per-wallet realized edge on Polymarket in-game trades. Wallets that
    keep losing are the flow you want to be on the other side of."""
    frames = []
    for f in glob.glob(str(DATA_DIR / "games" / league.key / "*" / "pm_trades.parquet")):
        gdir = Path(f).parent
        meta = json.loads((gdir / "meta.json").read_text())
        if meta.get("home_win") is None:
            continue
        t = pd.read_parquet(f)
        if t.empty or "bet_home" not in t:
            continue
        t["home_win"] = meta["home_win"]
        t["date"] = meta["local_date"]
        t["espn_id"] = meta["espn_id"]
        frames.append(t)
    if not frames:
        return ["no Polymarket trades collected"]
    t = pd.concat(frames, ignore_index=True)
    # price paid for the side bought, and payoff of that side
    paid = np.where(t["bet_home"], t["home_price"], 1 - t["home_price"])
    won = np.where(t["bet_home"], t["home_win"], 1 - t["home_win"])
    t["usd"] = paid * t["size"]
    t["pnl"] = (won - paid) * t["size"]
    w = t.groupby("wallet").agg(trades=("pnl", "size"), usd=("usd", "sum"), pnl=("pnl", "sum"),
                                games=("espn_id", "nunique"))
    w["roi"] = w["pnl"] / w["usd"]
    active = w[w["games"] >= 5]
    out = [f"Polymarket in-game fills: {len(t):,} by {len(w):,} wallets; wallets with >=5 games: {len(active):,}",
           f"share of $ volume from wallets with negative ROI (>=5 games): "
           f"{active.loc[active['roi'] < 0, 'usd'].sum() / max(active['usd'].sum(), 1):.1%}"]
    # skill persistence: ROI in first half of the dates vs second half
    dates = sorted(t["date"].astype(str).unique())
    cut = dates[len(dates) // 2]
    t["date"] = t["date"].astype(str)
    a = t[t["date"] <= cut].groupby("wallet").agg(pnl=("pnl", "sum"), usd=("usd", "sum"), g=("espn_id", "nunique"))
    b = t[t["date"] > cut].groupby("wallet").agg(pnl=("pnl", "sum"), usd=("usd", "sum"), g=("espn_id", "nunique"))
    j = a.join(b, lsuffix="_1", rsuffix="_2", how="inner")
    j = j[(j["g_1"] >= 3) & (j["g_2"] >= 3)]
    if len(j) > 20:
        r1, r2 = j["pnl_1"] / j["usd_1"], j["pnl_2"] / j["usd_2"]
        out.append(f"ROI persistence across halves (wallets active in both, n={len(j)}): "
                   f"spearman={r1.corr(r2, method='spearman'):+.3f}")
        q = pd.qcut(r1, 5, labels=False, duplicates="drop")
        out.append("2nd-half ROI by 1st-half ROI quintile: "
                   + ", ".join(f"Q{int(k) + 1}={v:+.3f}" for k, v in (j.assign(q=q, r2=r2).groupby("q")["r2"].mean()).items()))
    return out


def report(league: League, rebuild: bool = True) -> str:
    df = build(league) if rebuild else load(league)
    if df.empty:
        return "no data; run collect first"
    df = df[df["season_type"] != 1] if "season_type" in df else df  # drop preseason (starters rest)
    fresh = df[df["k_fresh"]] if "k_fresh" in df else df.iloc[:0]
    lines = [f"# {league.key.upper()} in-game market behaviour", "",
             f"rows={len(df):,}  games={df['espn_id'].nunique()}  dates {df['date'].min()}..{df['date'].max()}",
             f"rows with second-level Kalshi quotes (from trades): {len(fresh):,} in {fresh['espn_id'].nunique()} games. "
             "Short-horizon sections use only these; minute candles are too stale for them.", ""]

    lines.append("## Who is better calibrated? (log loss on the same rows, lower is better)")
    for cols in (["k_mid", "espn_home_wp"], ["k_mid", "pm_px"], ["k_mid", "pm_px", "espn_home_wp"]):
        d = df.dropna(subset=cols + ["home_win"])
        if len(d):
            lines.append(f"rows={len(d):,}: " + "  ".join(f"{c}={logloss(d[c], d['home_win']):.4f}" for c in cols))
    lines.append("")
    lines.append("## Calibration of Kalshi mid (favourite-longshot bias shows up at the ends)")
    lines.append(calibration(df).round(4).to_string(index=False))
    late = fresh[(fresh["sec_left"] < 180) & ~fresh["is_ot"]]
    if len(late):
        lines.append("\nLast 3 minutes of regulation only (fresh quotes):")
        lines.append(calibration(late).round(4).to_string(index=False))
    lines.append("")
    lines.append("## Strategy check: buy the favourite in the last 5 min of regulation (ask + fee, 1 entry per game per bucket)")
    lines.append(late_favorite(fresh).round(4).to_string(index=False))
    lines.append("")
    lines.append("## Overreaction / momentum")
    lines += overreaction(fresh)
    lines.append("")
    lines.append("## Order flow and cross-venue lead-lag")
    lines += flow(fresh)
    lines.append("")
    lines.append("## Cross-venue arbitrage (approximate; see arb.historical_scan caveats)")
    lines.append(summarize_scan(historical_scan(fresh)))
    lines.append("")
    lines.append("## Wallet-level behaviour (Polymarket)")
    lines += wallets(league)
    text = "\n".join(lines)
    out = DATA_DIR / "reports" / f"{league.key}_behavior.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text
