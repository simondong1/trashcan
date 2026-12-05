"""Stage 1: supervised warm-start of a Qwen3.5 model on live-game snapshots.

Teaches the output format (<p>0.63</p>) and a calibrated starting point
(target = Kalshi mid 5 minutes later). LoRA on the language model only.

    pip install "transformers>=5.2" "trl>=1.19" "peft>=0.22" datasets accelerate \
        flash-linear-attention causal-conv1d   # fast kernels for Qwen3.5's linear-attention layers
    accelerate launch training/qwen_sft.py --model Qwen/Qwen3.5-4B --data data/llm --league nba

Not run in this repo's CI (no GPU here); expect to adjust batch sizes.
Hardware guide (bf16 LoRA, 2k-token sequences):
    Qwen3.5-2B / 4B   1x 24 GB
    Qwen3.5-9B        1x 48-80 GB  (or QLoRA on 24 GB)
    Qwen3.5-35B-A3B   1x 80 GB with QLoRA, or 2-4x 80 GB bf16 (MoE: all experts must fit)
"""
from __future__ import annotations

import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", default="data/llm")
    ap.add_argument("--league", default="nba")
    ap.add_argument("--out", default="outputs/qwen-sft")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    args = ap.parse_args()

    files = {s: f"{args.data}/{args.league}_{s}_sft.jsonl" for s in ("train", "val")}
    ds = load_dataset("json", data_files=files)

    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        max_length=2048,
        assistant_only_loss=True,      # only the "<p>..</p>" answer is trained
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        report_to="none",
        # Qwen3.5 chat template: disable the thinking block for this fast,
        # answer-only task.
        chat_template_kwargs={"enable_thinking": False},
    )
    lora = LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        # full-attention + Gated DeltaNet (linear attention) projections and MLPs.
        # The vision tower uses different names (qkv, proj, linear_fc*), so it is left frozen.
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj", "up_proj", "down_proj"],
    )
    trainer = SFTTrainer(model=args.model, args=cfg, train_dataset=ds["train"], eval_dataset=ds["val"],
                         peft_config=lora)
    trainer.train()
    trainer.save_model(args.out)


if __name__ == "__main__":
    main()
