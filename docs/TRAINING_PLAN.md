# Training plan: in-game prediction-market model

Goal: trade **during** games on Kalshi / Polymarket by finding (1) arbitrage,
(2) prices that irrational or slow traders have pushed away from fair value,
and (3) information the market hasn't priced yet. Not a pregame picks model.

This plan is written against the data this repo already collects and the
baseline numbers it already produced (section 7). Read section 1 first: it
decides what is worth training at all.

---

## 1. Where in-game edge can come from (and where it can't)

| Edge | Real? | What it needs |
|---|---|---|
| **Speed on the play itself** | Not for you with free data. ESPN wall-clock is when the play happened; the API, TV and streams arrive later. People courtside and on official low-latency feeds have already traded. | Paid low-latency feed (Sportradar / Genius / league feeds). Out of scope here. |
| **Cross-venue arbitrage** (Kalshi vs Polymarket on the same game) | Yes but small and short-lived. The median Kalshi-Polymarket gap is 0.5¢ (p90 2.5¢, p99 5.5¢); after fees (Kalshi 0.07·p·(1-p), Polymarket sports 0.05·p·(1-p)) and spread, positive-edge moments are rare and mostly in the last minutes. | Second-level order books on both venues (`record`), accounts on both, fast execution, care with rules. |
| **Behavioral mispricing** (overreaction to runs, favourite-longshot bias, stale quotes after big swings, retail flow) | Plausible and measurable. The data here lets you test each one with game-clustered errors before you trust it. | The aligned dataset + `analyze`. |
| **Better fair value** (model + text the market is slow to read: injuries, foul trouble, ejections, garbage time) | This is where a model, and possibly an LLM, earns its keep. | Many seasons of play-by-play (free) + market history (this repo) + a text source. |
| **Being the maker, not the taker** | Often the largest edge in practice: you earn the spread (and Polymarket maker rebates) instead of paying it, and use the model to decide where to quote. | Model fair value + inventory/risk logic + order-book data. |

A useful framing: **the market is the baseline to beat**. In the first
results below, the Kalshi mid already beats ESPN's in-game win-probability
model. A model only has edge if it beats the mid *out of sample*, after
spread and fees.

---

## 2. Data

### Collected by this repo (free, public endpoints)

| Dataset | History available | Notes |
|---|---|---|
| ESPN play-by-play with wall-clock, ESPN win prob, pregame lines | Many seasons, all major leagues | Fair-value training set. Wall-clock is missing in older seasons (fine for fair value, not for market alignment). |
| Kalshi game markets: 1-min bid/ask candles, every trade + taker side | NBA from 2025 (KXNBAGAME), other leagues similar | Taker side lets us rebuild the bid/ask to the second (see 3). |
| Polymarket moneyline: price history, every fill + wallet | 2024-25 season onward for most leagues | Wallets let us measure *who* trades badly (section 5). |
| Live L2 order books (`record`) | Only from when you start running it | **Start this now.** Historical order-book depth is not available for free on either venue, and it is the data that arbitrage and market-making models need most. |

### Worth adding (mostly paid or manual)

1. **Live sportsbook odds** (Pinnacle / Circa as the sharpest reference; via OddsJam, The Odds API in-play, Unabated). Sharp-book in-play lines are the best single feature for "is the exchange off?".
2. **Official injury reports and lineups** (NBA publishes injury-report PDFs; beat-reporter feeds). This is the text an LLM can turn into features.
3. **Low-latency score feed** if you ever want to compete on speed (Sportradar, Genius Sports). Expensive; skip until the slower edges are proven.
4. **More leagues**: the collector already supports `cbb`, `nfl`, `cfb`, `nhl`, `wnba`. College basketball has thousands of thinly traded games, where mispricing is more likely and liquidity is lower.

---

## 3. Rules that keep the results honest

These are implemented in `dataset.py` / `models/fair_value.py`. Do not relax them.

1. **Decision time `t_dec = play wall-clock + latency`** (default 15 s). Features use data at or before `t_dec`; labels use data after. Rerun with `--latency 5/30/60` and require any edge to survive realistic latency.
2. **Fresh quotes only for short-horizon questions.** Kalshi minute candles are up to 60 s stale. Mixing them with fresh trade prices produced *fake* momentum (t ≈ 6) and *fake* arbitrage in the first pass of this analysis. The dataset now rebuilds bid/ask from the trade stream (a taker buy lifts the ask, a taker sell hits the bid) and flags `k_fresh`.
3. **Split by date, never by row.** Hundreds of rows per game share one outcome. Standard errors are clustered by game. With ~100 test games an edge needs a game-clustered |t| > 3 before you believe it.
4. **Settlement cross-check** against ESPN's final score drops bad venue matches. (The first matcher trusted Polymarket's `providerId` as an ESPN team id; it isn't, and about 5% of games were mismatched or had home/away flipped. Fixed.)
5. **Fees, spread and taker fills in every PnL.** Hold-to-settlement backtests pay the ask, not the mid.
6. **LLM-specific: pretraining contamination.** A model may already know a game's result from its pretraining data. Evaluate Qwen3.5 only on games after its release (Feb 2026), i.e. the 2026-27 season; for newer models use even later games.

---

## 4. Modeling roadmap

### Stage 0: baselines (done, `pmlive train`)
- **Fair model**: LightGBM on game state + pregame line only, trained on every game with play-by-play (market or not), monotone in score margin and pregame strength.
- **Market-residual model**: LightGBM whose starting point (`init_score`) is the logit of the Kalshi mid. It only learns *corrections* to the market from state, microstructure, cross-venue gap, ESPN win prob and the fair model's out-of-fold opinion. With early stopping, "no signal" ends with roughly zero trees, which is exactly the market.
- **Backtest**: taker entries at reconstructed ask/bid, Kalshi fee, hold to settlement, cooldown per game, at several edge thresholds.

### Stage 1: a strong fair-value model
- Train on 5-10 seasons of play-by-play per league (`collect --espn-only`).
- Add possession, bonus/foul situation, timeouts left, and (football) down/distance/field position, which are already in `plays.parquet`.
- Calibrate (isotonic on a held-out season). Target: beat ESPN's win probability on log loss. That's a sanity check, not an edge.

### Stage 2: market-residual / drift models (the money is here, if anywhere)
- Targets: `home_win − k_mid` (hold to settle) and `k_mid_p300 − k_mid` (5-minute drift).
- Features: fair − market gap, recent price move vs. recent scoring (overreaction), taker imbalance, Polymarket−Kalshi gap (lead-lag), spread, time left, **wallet-level flow** (share of recent Polymarket volume from historically losing vs winning wallets).
- Evaluate: log loss vs the mid; latency curve (5/15/30/60 s); PnL after fees with game-clustered t-stats; stability across seasons.
- Then: turn it into **quoting** (maker) logic, since paying the spread on every trade kills small edges.

### Stage 3: sequence model (optional, after `record` has a few months of data)
A small transformer/GRU over the merged event stream (plays + second-level book updates) per game. It only makes sense once you have L2 history; trades alone are too sparse.

### Stage 4: LLM (Qwen3.5 family), see next section

---

## 5. The LLM part

### What an LLM is good for here

1. **Reading text the numeric model can't**: play descriptions ("X injured", "X ejected", "flagrant foul", "X to locker room"), injury reports, lineup news, coach comments, social posts. Turn them into features (`star_out`, `injury_severity`, `garbage_time`, `rest_signal`) for the GBM.
2. **Market matching and rules reading** for arbitrage: deciding that two contracts on different venues really pay out on the same event (postponement, overtime/tie handling, settlement source). A rules mismatch is how a "risk-free" arb loses money.
3. **Direct probability forecasting** trained with RL on outcomes. This is a research bet; it has to beat both the market mid and the Stage 2 GBM on held-out games to be used.

What it is **not** good for: reacting faster than the market, or modelling pure numeric game state. A GBM does that better and in microseconds.

### Which model

Qwen3.5 (released Feb 2026, Apache-2.0) on Hugging Face: dense **0.8B, 2B, 4B, 9B, 27B** and MoE **35B-A3B, 122B-A10B, 397B-A17B**, with `-Base` checkpoints for 0.8B/2B/4B/9B/35B-A3B. Architecture: hybrid attention, with Gated DeltaNet (linear attention) layers and one full-attention layer every 4. It is natively multimodal with 262k context. Training support: `transformers` 5.26 (model types `qwen3_5`, `qwen3_5_moe`), TRL 1.19 (SFT, GRPO), PEFT 0.22, vLLM 0.34. Install `flash-linear-attention` + `causal-conv1d` for fast linear-attention kernels.

Newer checkpoints exist: **Qwen3.6-27B / 35B-A3B** (Apr 2026) and **Qwen3.8-27B** (Aug 2026) use the same `qwen3_5` architecture, so the same scripts work. **Qwen4-35B-A3B** came out on 2026-12-03 with a new `qwen4_moe` architecture; wait for tooling to settle.

Recommendation:
- **Iterate on Qwen3.5-4B** (one 24 GB GPU, LoRA, minutes per experiment). Prove there is signal here first.
- **Scale to Qwen3.5-35B-A3B** (≈3B active parameters, so inference is cheap and fast) or a 27B dense model (3.6/3.8) only if the 4B model beats the mid.
- Use **non-thinking mode** for the live path. A 16-token answer from a 4B model on vLLM is well under a second. Thinking mode is for offline analysis or text feature extraction.

### Data (already exported by `pmlive export-llm`)

Each example is a text snapshot of a live game: pregame line, score/clock,
scoring runs, the last five play descriptions, Kalshi bid/ask with the
5-minute change, the Polymarket price, and ESPN win prob. The answer is
`<p>0.63</p>`. Every 8th play is sampled per game, split by date into
train/val/test.

- `*_sft.jsonl`: target = Kalshi mid 5 minutes later. This has lower noise than the 0/1 result and teaches format and calibration.
- `*_rl.jsonl`: prompt + `home_win`, `market_p`, `future_p`, bid/ask, for GRPO and eval.

### Recipe

| Step | Script | Settings | Compute (4B) |
|---|---|---|---|
| A. SFT warm-start | `training/qwen_sft.py` | LoRA r=32 on attention + DeltaNet + MLP projections (vision tower frozen), lr 1e-4 cosine, 1 epoch, answer-only loss, `enable_thinking=False` | < 1 h on 1×H100 for ~25k examples |
| B. GRPO on outcomes | `training/qwen_grpo.py` | 8 samples per prompt, Brier reward (or clipped log score), lr 1e-6, β=0, DAPO loss; `--think` for reasoning traces | 1-3 h non-thinking; ~10× more with thinking |
| C. Evaluate | `training/eval_llm.py` | log loss vs Kalshi mid on test dates (2026-27 season only, see contamination), fee-aware PnL | minutes with vLLM |

Why a **proper scoring rule** as the reward: Brier and log score are maximised
only by reporting your true belief, so RL pushes toward calibration rather
than confident guessing. Because GRPO compares samples *within* a prompt,
subtracting the market's own score would change nothing. The market price
is in the prompt, and beating it is judged in evaluation.

### Variant that is more likely to pay off: LLM as feature extractor

1. Have a large model (or a person) label a few thousand play/news snippets with structured flags (`player_out`, `minutes_impact`, `garbage_time`, `injury_severity`).
2. SFT Qwen3.5-2B/4B to emit those flags as JSON (distillation).
3. Feed the flags into the Stage 2 GBM. The GBM stays the pricer; the LLM only reads.

This keeps the live path fast, is easier to evaluate, and directly targets
the information that markets are slowest to absorb.

### Pitfalls specific to the LLM

- **Label noise**: one 0/1 result per game, hundreds of near-duplicate rows. Sample sparsely, weight per game, and expect to need many games (seasons, multiple leagues).
- **Copying the market**: with the price in the prompt, the easy solution is to echo it. That is fine as a prior; only out-of-sample deviations that pay after fees matter.
- **Contamination**: see rule 6 in section 3.
- **Overconfidence after RL**: check reliability diagrams on validation and stop early when calibration degrades.

---

## 6. Arbitrage track (runs in parallel with modelling)

1. `pmlive record` during every slate. It costs nothing and creates the order-book history you can't buy cheaply.
2. From the recordings: how often does `cost_all_in < 1` with real depth on both legs, and for how many seconds? (`arb.live_scan` has the per-snapshot math.)
3. Before trading: read both venues' rules for the sport (OT, postponement, settlement source). Check Polymarket's geographic restrictions for where you are; Kalshi is a CFTC-regulated US exchange.
4. Execution: send the less liquid leg first; if the second leg moves, decide in advance whether to hedge or carry. Start with tiny size, because legging risk is the main loss source.

---

## 7. Current baseline results

From `pmlive analyze` and `pmlive train` on NBA data collected 2026-12-05
(full reports are written to `data/reports/`). Preseason excluded.

### Data gathered

| | |
|---|---|
| Market-era games (2025-26 incl. play-in/playoffs, 2026-27 to Dec 4) | 1,791 — Kalshi matched 1,753, Polymarket 1,780 |
| Games with full tick data | 1,470 — **39.7M Kalshi trades**, **5.5M Polymarket fills** from 151k wallets |
| Play-by-play only (2022-23 to 2024-25) | 4,111 games (fair-value training) |
| Aligned in-game rows | 712,786 (630k with second-level Kalshi quotes) |
| Game-state rows (fair model) | 2.43M |
| LLM export (every 8th play) | 64,396 train · 5,097 val (2026 playoffs) · 10,958 test (2026-27 season, after Qwen3.5's release) |

### Findings

| Question | Result | Verdict |
|---|---|---|
| Who is calibrated best? (637k rows) | log loss: Kalshi mid **0.4315**, Polymarket 0.4312, ESPN win prob 0.4431 | The market is the bar; ESPN's model is clearly worse. |
| Favourite-longshot bias, late game | At the *mid*, favourites at 70-90¢ in the last 3 min won 6-7¢ more often than priced (t 2.4-3.2). As a strategy (buy at ask, pay fee, one entry per game per bucket): **2025-26 negative in every bucket; 2026-27 +1 to +5¢ with t ≤ 2.1** | Not robust. Edge at the mid disappears after spread and fees. Monitor 2026-27. |
| Overreaction to runs | No overreaction. Slight continuation: +0.6¢ over 5 min after a home 8-0 run (t 3.0); +0.3¢ after a ≥4¢ move in 60 s (t 4.9) | Real but far below spread + fee (~1.5¢+) for a taker. Useful for a maker: don't quote against a move. May partly be quote-reconstruction lag. |
| Taker order-flow imbalance | 5-min imbalance ≥ 50% predicts +0.1¢ (t 1.6) | Nothing. |
| Lead-lag between venues | When they differ by ≥2¢, Polymarket's last price closes 2.7¢ of the gap in 5 min (t 36), Kalshi 0.4¢ (t 5.6) | Kalshi leads NBA price discovery. Partly Polymarket last-trade staleness; if PM's *resting orders* lag too, that is a pick-off/arb opportunity. Needs `record` data. |
| Cross-venue arb (approximate) | |PM − Kalshi| median 0.5¢, p99 5.5¢. 5% of rows show positive edge after fees (assumed 0.5¢ PM half-spread), 11% in the last 2 min | Upper bound. Confirm with recorded books and depth before believing any of it. |
| "Smart" vs "dumb" Polymarket wallets | 40% of $ volume from wallets with negative ROI; ROI does not persist from the first half of the sample to the second (Spearman −0.006) | Past PnL alone doesn't identify sharp wallets. Try richer wallet features (timing vs. price moves, size, maker/taker). |
| Models (test: 367 games, 2026 playoffs + 2026-27) | log loss: Kalshi mid **0.4416**, market-residual GBM 0.4418, ESPN 0.4490, state-only fair GBM 0.4657 | No model beats the market. The residual GBM found nothing durable to correct. |
| Backtests (taker, hold to settlement, Kalshi fee) | Residual model: −2.2¢ to +0.3¢/contract, all |t| < 0.7. Fair model: −2.5 to −3.4¢ (t ≈ −1.5) | No edge. (An earlier, smaller sample showed the fair model at +4¢; with 6× the data it flipped. Small samples lie.) |

**Bottom line.** On NBA moneylines, with free data and taker execution, the
market was efficient to within spread + fees on everything tested here. That
changes what to train for. Edge, if it exists, will come from:
1. **Information the market doesn't have yet.** This is the case for the LLM reading text (section 5).
2. **Being the maker:** earn the spread and use the models only to decide where to quote.
3. **Polymarket lagging Kalshi**, if the recorded books confirm it.
4. **Thinner markets:** college basketball, smaller leagues, props. Rerun all of this with `--league cbb`.
5. **Faster or better data**, such as a sharp-book in-play feed.

---

## 8. Next steps checklist

- [ ] Run `record` for every NBA/CBB/NHL slate from now on.
- [ ] Run the same pipeline for `cbb` (thousands of thinly traded games) and `nhl`; edges are more likely where liquidity is thin.
- [ ] Collect 5+ seasons of ESPN play-by-play per league for the fair model.
- [ ] Add a sharp-book in-play odds feed as a feature.
- [ ] Stage 2 residual/drift models with the latency curve and wallet-flow features.
- [ ] LLM: export → SFT (Qwen3.5-4B) → GRPO → eval on 2026-27 games only; in parallel, the LLM-as-feature-extractor variant.
- [ ] Only after something beats the mid out of sample with game-clustered |t| > 3: paper-trade live for a few weeks, then small size.
