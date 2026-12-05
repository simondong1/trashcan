"""Trading fee models (per contract/share, in dollars).

Polymarket (docs.polymarket.com/trading/fees, checked 2026-12):
    fee = shares * feeRate * p * (1 - p), takers only; sports feeRate = 0.05.
    Each market's own rate is in gamma `feeSchedule.rate`.

Kalshi: quadratic fee = rate * contracts * p * (1 - p). The general taker
rate is 0.07; series with fee_type `quadratic_with_maker_fees` also charge
makers 0.0175. Check the series' fee_type / fee_multiplier (GET /series) and
Kalshi's current fee schedule before trusting these defaults.
"""
from __future__ import annotations

import numpy as np

KALSHI_TAKER = 0.07
KALSHI_MAKER = 0.0175
PM_SPORTS_TAKER = 0.05


def kalshi_fee(p, maker: bool = False, multiplier: float = 1.0, maker_fees: bool = True):
    p = np.asarray(p, dtype=float)
    rate = (KALSHI_MAKER if maker_fees else 0.0) if maker else KALSHI_TAKER
    return rate * multiplier * p * (1 - p)


def polymarket_fee(p, maker: bool = False, rate: float = PM_SPORTS_TAKER):
    p = np.asarray(p, dtype=float)
    return np.zeros_like(p) if maker else rate * p * (1 - p)


def buy_cost(venue: str, p, maker: bool = False):
    """All-in cost of buying one $1 contract at price p."""
    f = kalshi_fee(p, maker) if venue == "kalshi" else polymarket_fee(p, maker)
    return np.asarray(p, dtype=float) + f
