"""Score a fine-tuned model on held-out dates against the market.

The only number that matters: log loss of the model vs log loss of the
Kalshi mid on the same test rows, and the PnL of trading the difference
after spread and fees. A model that cannot beat the mid has no edge, no
matter how good its answers read.

    python training/eval_llm.py --model outputs/qwen-grpo --base Qwen/Qwen3.5-4B --data data/llm --league nba
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from qwen_grpo import parse_p


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-3, 1 - 1e-3)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def kalshi_fee(p):
    return 0.07 * p * (1 - p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="merged model dir, or LoRA adapter dir with --base")
    ap.add_argument("--base", default=None)
    ap.add_argument("--data", default="data/llm")
    ap.add_argument("--league", default="nba")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--edge", type=float, default=0.02)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(l) for l in open(f"{args.data}/{args.league}_{args.split}_rl.jsonl")]
    if args.limit:
        rows = rows[: args.limit]
    llm = LLM(model=args.base or args.model, enable_lora=bool(args.base), max_model_len=4096)
    lora = LoRARequest("ft", 1, args.model) if args.base else None
    sp = SamplingParams(temperature=0.0, max_tokens=16)
    outs = llm.chat([r["prompt"] for r in rows], sp, lora_request=lora,
                    chat_template_kwargs={"enable_thinking": False})
    p = np.array([parse_p(o.outputs[0].text) for o in outs], dtype=float)
    ok = ~np.isnan(p)
    y = np.array([r["home_win"] for r in rows])
    mkt = np.array([r["market_p"] for r in rows])
    print(f"parsed {ok.mean():.1%} of {len(rows)}")
    print(f"log loss  model {logloss(p[ok], y[ok]):.4f}   market mid {logloss(mkt[ok], y[ok]):.4f}")

    bid = np.array([r["k_bid"] for r in rows]); ask = np.array([r["k_ask"] for r in rows])
    pnl = []
    for pi, yi, b, a in zip(p, y, bid, ask):
        if math.isnan(pi):
            continue
        if pi - a - kalshi_fee(a) > args.edge:
            pnl.append(yi - a - kalshi_fee(a))
        elif b - pi - kalshi_fee(1 - b) > args.edge:
            pnl.append((1 - yi) - (1 - b) - kalshi_fee(1 - b))
    if pnl:
        print(f"trades {len(pnl)}  mean pnl/contract {np.mean(pnl):+.4f}  (rows are correlated within a game: "
              f"check significance by game before believing it)")


if __name__ == "__main__":
    main()
