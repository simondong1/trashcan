"""Command line entry point: python -m pmlive.cli <command> --help"""
from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta

from . import leagues


def _d(s: str) -> date:
    return date.fromisoformat(s)


def main(argv=None):
    p = argparse.ArgumentParser(prog="pmlive")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="download finished games (ESPN + Kalshi + Polymarket)")
    c.add_argument("--league", default="nba")
    c.add_argument("--start", type=_d, required=True)
    c.add_argument("--end", type=_d, default=date.today() - timedelta(days=1))
    c.add_argument("--no-trades", action="store_true", help="skip tick-level trades (much faster)")
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--force", action="store_true")
    c.add_argument("--espn-only", action="store_true", help="play-by-play only (past seasons, for the fair-value model)")

    b = sub.add_parser("build", help="align plays with market prices -> data/processed/<league>_inplay.parquet")
    b.add_argument("--league", default="nba")
    b.add_argument("--latency", type=float, default=15.0, help="seconds between a play and when you could act on it")

    a = sub.add_parser("analyze", help="calibration, overreaction and arbitrage report")
    a.add_argument("--league", default="nba")

    t = sub.add_parser("train", help="fair-value model + backtest vs market prices")
    t.add_argument("--league", default="nba")
    t.add_argument("--test-frac", type=float, default=0.3)
    t.add_argument("--latency", type=float, default=15.0)

    s = sub.add_parser("scan-arb", help="live cross-venue arbitrage snapshot for today's games")
    s.add_argument("--league", default="nba")
    s.add_argument("--min-edge", type=float, default=0.0)

    r = sub.add_parser("record", help="poll live order books of in-progress games to build your own L2 history")
    r.add_argument("--league", default="nba")
    r.add_argument("--interval", type=float, default=5.0)
    r.add_argument("--hours", type=float, default=6.0)

    e = sub.add_parser("export-llm", help="write SFT / GRPO JSONL for Qwen fine-tuning")
    e.add_argument("--league", default="nba")
    e.add_argument("--every", type=int, default=8, help="keep every Nth play per game")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    lg = leagues.get(args.league)

    if args.cmd == "collect":
        from .collect import collect_range
        metas = collect_range(lg, args.start, args.end, trades=not args.no_trades, workers=args.workers,
                              force=args.force, espn_only=args.espn_only)
        nk = sum(1 for m in metas if m.get("kalshi"))
        npm = sum(1 for m in metas if m.get("polymarket"))
        print(f"games={len(metas)} with_kalshi={nk} with_polymarket={npm}")
    elif args.cmd == "build":
        from .dataset import build
        df = build(lg, latency_s=args.latency)
        print(f"rows={len(df)} games={df['espn_id'].nunique() if len(df) else 0}")
    elif args.cmd == "analyze":
        from .behavior import report
        print(report(lg))
    elif args.cmd == "train":
        from .models.fair_value import train_and_backtest
        print(train_and_backtest(lg, test_frac=args.test_frac, latency_s=args.latency))
    elif args.cmd == "scan-arb":
        from .arb import live_scan
        live_scan(lg, min_edge=args.min_edge)
    elif args.cmd == "record":
        from .recorder import record
        record(lg, interval_s=args.interval, hours=args.hours)
    elif args.cmd == "export-llm":
        from .llm.export import export
        print(export(lg, every=args.every))


if __name__ == "__main__":
    main()
