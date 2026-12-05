"""Baseline models and a hold-to-settlement backtest.

Two models, both predicting P(home wins) from what is known at t_dec:

  fair   game state + pregame line only (no market prices). This is the
         "what should the price be" model. It can be trained on any game
         with play-by-play, market or not.
  full   fair features + market prices and microstructure. If this beats
         the market mid out of sample, the extra features carry edge.

Split is by date (train on earlier games, test on later ones), never by
row: rows of one game are highly correlated and a row split leaks.
"""
from __future__ import annotations

import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..behavior import clustered, logloss
from ..dataset import DATA_DIR, build, state_frame
from ..fees import kalshi_fee
from ..leagues import League

STATE = ["score_diff", "sec_left_f", "period", "is_ot", "frac_left", "pre_logit", "pre_spread_home",
         "pre_total", "total_pts", "run_120", "run_300", "lead_per_rt", "exp_margin_left"]
MARKET = ["k_logit", "pm_minus_k", "k_spread", "k_ret_60", "k_ret_300", "k_vol_300", "k_imb_300",
          "pm_imb_300", "espn_logit"]


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def features(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    x["score_diff"] = df["score_diff"]
    x["sec_left_f"] = df["sec_left"].where(~df["is_ot"], df["sec_left"])  # OT: seconds left in OT
    x["period"] = df["period"]
    x["is_ot"] = df["is_ot"].astype(float)
    x["frac_left"] = df["frac_left"]
    x["pre_logit"] = _logit(df["pre_home_prob"])
    x["pre_spread_home"] = df["pre_spread_home"]
    x["pre_total"] = df["pre_total"]
    x["total_pts"] = df["total_pts"]
    x["run_120"] = df["run_120"]
    x["run_300"] = df["run_300"]
    # lead in units of remaining-time standard deviation (scoring ~ random walk)
    x["lead_per_rt"] = df["score_diff"] / np.sqrt(df["sec_left"].fillna(0) + 30)
    # points the pregame spread still "expects" the home team to add
    x["exp_margin_left"] = -df["pre_spread_home"] * df["frac_left"]
    col = lambda c: df[c] if c in df else pd.Series(np.nan, index=df.index)
    x["k_logit"] = _logit(col("k_mid"))
    x["pm_minus_k"] = col("pm_px") - col("k_mid")
    x["k_spread"] = col("k_ask") - col("k_bid")
    for c in ("k_ret_60", "k_ret_300", "k_vol_300", "k_imb_300", "pm_imb_300"):
        x[c] = col(c)
    x["espn_logit"] = _logit(col("espn_home_wp"))
    return x


def _lgb(monotone: list[int], **kw) -> lgb.LGBMClassifier:
    params = dict(n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=500,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
    params.update(kw)
    return lgb.LGBMClassifier(monotone_constraints=monotone, **params)


def _fit(x, y, w, cols, monotone: dict, val=None, init=None, val_init=None, **kw) -> lgb.LGBMClassifier:
    m = _lgb([monotone.get(c, 0) for c in cols], **kw)
    fit_kw = {"sample_weight": w}
    if init is not None:
        fit_kw["init_score"] = init
    if val is not None:
        xv, yv, wv = val
        fit_kw.update(eval_set=[(xv[cols], yv)], eval_sample_weight=[wv],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        if val_init is not None:
            fit_kw["eval_init_score"] = [val_init]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(x[cols], y, **fit_kw)
    return m


def _predict(m: lgb.LGBMClassifier, x: pd.DataFrame, cols: list[str], init=None) -> np.ndarray:
    raw = m.booster_.predict(x[cols], raw_score=True, num_iteration=m.best_iteration_ or None)
    if init is not None:
        raw = raw + init
    return 1 / (1 + np.exp(-raw))


def backtest(test: pd.DataFrame, p: np.ndarray, thresholds=(0.0, 0.01, 0.02, 0.04), cooldown_s: float = 120.0) -> pd.DataFrame:
    """Taker entries at the reconstructed Kalshi ask/bid, Kalshi taker fee,
    1 contract per signal, at most one entry per game+side per cooldown,
    held to settlement."""
    d = test.assign(p=p).dropna(subset=["k_bid", "k_ask"]).sort_values(["espn_id", "t_dec"])
    d = d[(d["k_ask"] < 0.99) & (d["k_bid"] > 0.01)]
    fee_buy_home = kalshi_fee(d["k_ask"])
    fee_buy_away = kalshi_fee(1 - d["k_bid"])
    d["edge_home"] = d["p"] - d["k_ask"] - fee_buy_home
    d["edge_away"] = (d["k_bid"] - d["p"]) - fee_buy_away
    rows = []
    for thr in thresholds:
        trades = []
        for side, edge_col in (("home", "edge_home"), ("away", "edge_away")):
            cand = d[d[edge_col] > thr]
            last = {}
            for r in cand.itertuples(index=False):
                t = r.t_dec.timestamp()
                if t - last.get(r.espn_id, -1e18) < cooldown_s:
                    continue
                last[r.espn_id] = t
                if side == "home":
                    cost = r.k_ask + float(kalshi_fee(r.k_ask)); payoff = r.home_win
                else:
                    cost = (1 - r.k_bid) + float(kalshi_fee(1 - r.k_bid)); payoff = 1 - r.home_win
                trades.append({"espn_id": r.espn_id, "side": side, "pnl": payoff - cost, "edge": getattr(r, edge_col)})
        t = pd.DataFrame(trades)
        if t.empty:
            rows.append({"threshold": thr, "trades": 0})
            continue
        m, se, n = clustered(t["pnl"], t["espn_id"])
        rows.append({"threshold": thr, "trades": len(t), "games": n, "pred_edge": t["edge"].mean(),
                     "pnl_per_contract": m, "se": se, "t": m / se if se else np.nan, "total_pnl": t["pnl"].sum()})
    return pd.DataFrame(rows)


def train_and_backtest(league: League, test_frac: float = 0.3, latency_s: float = 15.0) -> str:
    """Fair model on all play-by-play; market-residual model on market rows;
    both evaluated on the most recent `test_frac` of market dates."""
    mkt = build(league, latency_s=latency_s).dropna(subset=["home_win", "score_diff", "sec_left"]).copy()
    st = state_frame(league).dropna(subset=["home_win", "score_diff", "sec_left"]).copy()
    # drop preseason games: starters rest and markets behave differently
    mkt = mkt[mkt["season_type"] != 1] if "season_type" in mkt else mkt
    st = st[st["season_type"] != 1] if "season_type" in st else st
    mdates = sorted(mkt["date"].astype(str).unique())
    split = mdates[int(len(mdates) * (1 - test_frac))]          # test = market games on/after split
    val_split = mdates[int(len(mdates) * (1 - test_frac) * 0.8)]  # val = last 20% of market train dates

    # ---------- fair model: game state only, all games before the test split
    mono_state = {"score_diff": 1, "pre_logit": 1, "pre_spread_home": -1, "lead_per_rt": 1, "exp_margin_left": 1}
    st = st[st["date"].astype(str) < split]
    xs, ys = features(st), st["home_win"].astype(int)
    ws = 1.0 / st.groupby("espn_id")["espn_id"].transform("size")
    st_val = st["date"].astype(str) >= val_split
    fair = _fit(xs[~st_val], ys[~st_val], ws[~st_val], STATE, mono_state, val=(xs[st_val], ys[st_val], ws[st_val]))
    # out-of-fold fair predictions for market train rows (so the residual model
    # never sees a fair prediction made with its own game in training)
    from sklearn.model_selection import GroupKFold
    oof = pd.Series(np.nan, index=st.index)
    for tr_i, te_i in GroupKFold(n_splits=5).split(xs, ys, st["espn_id"]):
        m = _fit(xs.iloc[tr_i], ys.iloc[tr_i], ws.iloc[tr_i], STATE, mono_state,
                 n_estimators=max(fair.best_iteration_ or 300, 50))
        oof.iloc[te_i] = _predict(m, xs.iloc[te_i], STATE)
    oof_map = dict(zip(zip(st["espn_id"], st["ts"].astype(str)), oof))

    # ---------- market-residual model: starts at the market price, learns corrections
    x = features(mkt)
    key = list(zip(mkt["espn_id"], mkt["ts"].astype(str)))
    is_te = mkt["date"].astype(str) >= split
    x["fair_logit"] = _logit(np.where(is_te, _predict(fair, x, STATE), [oof_map.get(k, np.nan) for k in key]))
    x["fair_minus_k"] = x["fair_logit"] - x["k_logit"]
    cols = STATE + MARKET + ["fair_logit", "fair_minus_k"]
    y = mkt["home_win"].astype(int)
    w = 1.0 / mkt.groupby("espn_id")["espn_id"].transform("size")
    is_va = (mkt["date"].astype(str) >= val_split) & ~is_te
    is_tr = ~is_va & ~is_te
    init = x["k_logit"].to_numpy()
    resid = _fit(x[is_tr], y[is_tr], w[is_tr], cols, {"fair_minus_k": 1},
                 val=(x[is_va], y[is_va], w[is_va]), init=init[is_tr.to_numpy()], val_init=init[is_va.to_numpy()],
                 learning_rate=0.01, num_leaves=15, min_child_samples=2000)

    te = mkt[is_te].copy()
    te["p_fair"] = _predict(fair, x[is_te], STATE)
    te["p_resid"] = _predict(resid, x[is_te], cols, init=init[is_te.to_numpy()])

    lines = [f"# {league.key.upper()} fair-value baseline (latency {latency_s:.0f}s)",
             f"fair model: {st['espn_id'].nunique()} games of play-by-play before {split} "
             f"(best iteration {fair.best_iteration_})",
             f"residual model: market games train < {val_split} ({mkt[is_tr]['espn_id'].nunique()}), "
             f"val ({mkt[is_va]['espn_id'].nunique()}), test >= {split} ({te['espn_id'].nunique()}); "
             f"trees kept: {resid.best_iteration_}", ""]
    for name, sub in (("all test rows", te), ("test rows with fresh Kalshi quotes", te[te["k_fresh"]])):
        s = sub.dropna(subset=["k_mid", "espn_home_wp"])
        if len(s) == 0:
            continue
        lines.append(f"## log loss, {name} (n={len(s):,}, games={s['espn_id'].nunique()})")
        for c in ("p_fair", "espn_home_wp", "k_mid", "p_resid"):
            lines.append(f"  {c:14s} {logloss(s[c], s['home_win']):.4f}")
    lines.append("")
    fresh = te[te["k_fresh"]]
    if len(fresh):
        lines.append("## Backtest: residual model vs Kalshi quotes, taker, hold to settlement (fresh rows only)")
        lines.append(backtest(fresh, fresh["p_resid"].to_numpy()).round(4).to_string(index=False))
        lines.append("\n## Same with the state-only fair model (ignores what the market knows)")
        lines.append(backtest(fresh, fresh["p_fair"].to_numpy()).round(4).to_string(index=False))
    if resid.best_iteration_:
        imp = pd.Series(resid.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
        lines.append("\n## residual model feature importance (gain share)")
        lines.append((imp / max(imp.sum(), 1e-9)).round(3).head(12).to_string())
    text = "\n".join(lines)
    out = DATA_DIR / "reports" / f"{league.key}_baseline.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    mdir = DATA_DIR / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    fair.booster_.save_model(str(mdir / f"{league.key}_fair.txt"))
    resid.booster_.save_model(str(mdir / f"{league.key}_resid.txt"))
    (mdir / f"{league.key}_features.json").write_text(json.dumps({"state": STATE, "resid": cols}))
    return text
