# pmlive — in-game prediction-market data, arbitrage and mispricing research

Collects **live-game** data for sports prediction markets (Kalshi + Polymarket),
lines every market price up with the play that was happening at that second,
and gives you the baselines you need before training anything bigger
(gradient-boosted fair value, market-residual model, backtest, and an LLM
fine-tuning pipeline for the Qwen3.5 family).

The training plan, including what an LLM is and isn't good for here, is in
**[docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md)**.

## What it collects

| Source | What | Granularity | Auth |
|---|---|---|---|
| ESPN site API | play-by-play with **wall-clock time** of every play, score/clock/period, football down & distance, ESPN's own live win probability, pregame moneyline/spread/total | per play | none |
| Kalshi | game-winner markets (one per team), 1-min candles with **bid/ask**, **every trade with taker side**, live order books | per trade / 1 min | none for reads |
| Polymarket | moneyline market per game, price history per outcome token, **every fill with wallet address**, live order books | per fill / ~1 min | none for reads |
| `record` (you run it) | your own second-level L2 order-book history for both venues + live score | every N s | none |

Kalshi moves older data to `/historical/*` endpoints; the collector picks
the right tier automatically. All requests are throttled per host and
finished-game responses are cached under `data/raw/http_cache`.

Leagues configured: `nba`, `wnba`, `cbb` (men's college basketball), `nfl`,
`cfb`, `nhl` (`mlb` is listed but its clock-based features don't apply).

## Quick start

```bash
pip install -r requirements.txt

# 1. finished games: ESPN + Kalshi + Polymarket, with every trade
python -m pmlive.cli collect --league nba --start 2026-10-20 --end 2026-12-04
#    faster, prices only (no tick trades); can be backfilled later by rerunning without --no-trades
python -m pmlive.cli collect --league nba --start 2025-10-01 --end 2026-06-30 --no-trades
#    past seasons of play-by-play only, for the fair-value model
python -m pmlive.cli collect --league nba --start 2022-10-18 --end 2025-06-25 --espn-only

# 2. align plays with market quotes -> data/processed/nba_inplay.parquet
python -m pmlive.cli build --league nba --latency 15

# 3. where do traders get it wrong? -> data/reports/nba_behavior.md
python -m pmlive.cli analyze --league nba

# 4. fair-value + market-residual models, backtest after fees -> data/reports/nba_baseline.md
python -m pmlive.cli train --league nba

# 5. LLM datasets (SFT + GRPO JSONL) -> data/llm/
python -m pmlive.cli export-llm --league nba

# live, during games
python -m pmlive.cli scan-arb --league nba            # cross-venue arb snapshot with fees
python -m pmlive.cli record --league nba --interval 3 # build your own order-book history
```

## Layout

```
pmlive/
  http.py              throttled, retrying, caching HTTP client
  leagues.py           per-league venue ids and clock rules
  collectors/          espn.py, kalshi.py, polymarket.py
  match.py             same game across ESPN / Kalshi / Polymarket (fuzzy names, both teams must match)
  collect.py           per-game download -> data/games/<league>/<espn_id>/
  dataset.py           as-of alignment, trade-reconstructed quotes, labels -> data/processed/
  fees.py              Kalshi + Polymarket fee models
  arb.py               historical cross-venue scan + live scanner
  behavior.py          calibration, overreaction, order flow, lead-lag, wallet-level skill
  models/fair_value.py fair-value GBM, market-residual GBM, backtest
  recorder.py          live order-book recorder
  llm/export.py        chat-format JSONL for SFT / GRPO
training/
  qwen_sft.py          LoRA SFT warm-start (TRL)
  qwen_grpo.py         GRPO with Brier / log-score reward on real outcomes (TRL)
  eval_llm.py          model vs market log loss + fee-aware PnL on held-out dates (vLLM)
docs/TRAINING_PLAN.md
```

## Per-game files (`data/games/<league>/<espn_id>/`)

| file | columns (main) |
|---|---|
| `meta.json` | teams, result, pregame line, matched Kalshi tickers / Polymarket tokens, season type |
| `plays.parquet` | `ts` (wall clock), `period`, `clock`, `sec_left`, scores, `type`, `text`, `espn_home_wp`, football `down/distance/yards_to_endzone` |
| `kalshi_{home,away}_candles.parquet` | `ts`, `bid`, `ask`, `close`, `volume`, `open_interest` (1 min) |
| `kalshi_{home,away}_trades.parquet` | `ts`, `yes_price`, `count`, `taker_side` |
| `pm_home_prices.parquet` | `ts`, `price` (home token) |
| `pm_trades.parquet` | `ts`, `outcome`, `side`, `price`, `size`, `wallet`, `home_price`, `bet_home` |

## Aligned dataset (`data/processed/<league>_inplay.parquet`)

One row per play (last play per wall-clock second). All prices are
P(home wins). `t_dec = play time + latency`: features use data at or before
`t_dec`, labels use data after it.

- game state: `score_diff`, `sec_left`, `period`, `is_ot`, `frac_left`, `run_120`, `run_300`, `pre_home_prob`, `pre_spread_home`, `pre_total`, `espn_home_wp`
- Kalshi: `k_bid`, `k_ask`, `k_mid` (reconstructed from the trade stream to the second when `k_fresh`, else from minute candles), `k_last`, `k_ret_60/300`, `k_vol_60/300`, `k_imb_60/300` (taker imbalance)
- Polymarket: `pm_px`, `pm_vol_300`, `pm_imb_300`
- labels: `home_win`, `k_mid_p60`, `k_mid_p300`, `pm_px_p60`, `pm_px_p300` (future prices; settlement value once the game is over)

## Ground rules baked into the code

- **No look-ahead:** every market feature is as-of `t_dec`; ESPN wall-clock is the *earliest* you could know a play, so a latency is added on top.
- **Split by date, never by row**, and cluster standard errors by game.
- **Settlement cross-check:** a venue whose settlement disagrees with ESPN's final score is dropped for that game (catches bad matches and flipped sides).
- **Fees and spread in every PnL**, taker fills at the ask/bid.
