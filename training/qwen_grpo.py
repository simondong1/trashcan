"""Stage 2: reinforcement learning on real outcomes with a proper scoring rule.

GRPO samples several answers per game snapshot and pushes the model toward
the answers that scored better. The reward is the Brier score (or clipped
log score) of the stated probability against the actual result. A proper
scoring rule is maximised only by the model's honest probability, so the
model is rewarded for calibration, not for confident guesses.

Because GRPO compares answers *within* a prompt, subtracting the market's
own score from the reward would not change anything: the model is already
being compared against itself. To make it learn "where the market is
wrong", the prompt contains the market price, and evaluation (eval_llm.py)
always compares against the market on held-out dates.

    accelerate launch training/qwen_grpo.py --model outputs/qwen-sft --data data/llm --league nba
    # faster rollouts: add --vllm (needs vllm>=0.34 with Qwen3.5 support)

Not run here (no GPU). Start small (Qwen3.5-4B) and only scale up once the
4B model beats the market mid on validation log loss.
"""
from __future__ import annotations

import argparse
import math
import re

from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

P_RE = re.compile(r"<p>\s*([01](?:\.\d+)?)\s*</p>")


def _text(c) -> str:
    # conversational datasets give [{"role": "assistant", "content": ...}]
    if isinstance(c, list):
        return c[-1]["content"] if c else ""
    return c or ""


def parse_p(text: str) -> float | None:
    m = P_RE.findall(text)
    if not m:
        return None
    p = float(m[-1])
    return p if 0.0 <= p <= 1.0 else None


def brier_reward(completions, home_win, **kw) -> list[float]:
    out = []
    for c, y in zip(completions, home_win):
        p = parse_p(_text(c))
        out.append(-1.0 if p is None else 1.0 - (p - y) ** 2)
    return out


def log_reward(completions, home_win, **kw) -> list[float]:
    out = []
    for c, y in zip(completions, home_win):
        p = parse_p(_text(c))
        if p is None:
            out.append(-5.0)
            continue
        p = min(max(p, 0.01), 0.99)
        out.append(math.log(p if y == 1 else 1 - p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="outputs/qwen-sft")
    ap.add_argument("--data", default="data/llm")
    ap.add_argument("--league", default="nba")
    ap.add_argument("--out", default="outputs/qwen-grpo")
    ap.add_argument("--reward", choices=["brier", "log"], default="brier")
    ap.add_argument("--think", action="store_true", help="let the model reason before answering (slower)")
    ap.add_argument("--vllm", action="store_true")
    args = ap.parse_args()

    files = {s: f"{args.data}/{args.league}_{s}_rl.jsonl" for s in ("train", "val")}
    ds = load_dataset("json", data_files=files)

    cfg = GRPOConfig(
        output_dir=args.out,
        learning_rate=1e-6,
        num_generations=8,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        max_completion_length=512 if args.think else 16,
        temperature=1.0,
        beta=0.0,
        loss_type="dapo",
        num_train_epochs=1,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=200,
        report_to="none",
        chat_template_kwargs={"enable_thinking": args.think},
        use_vllm=args.vllm,
        vllm_mode="colocate",
    )
    lora = LoraConfig(r=32, lora_alpha=64, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=[brier_reward if args.reward == "brier" else log_reward],
        args=cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        peft_config=lora,
    )
    trainer.train()
    trainer.save_model(args.out)


if __name__ == "__main__":
    main()
