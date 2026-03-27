#!/usr/bin/env python3
"""
Debug utility: print the tokenization and label-masking procedure for a single example.

This mirrors the logic in train_router_sft.py so that we can visually inspect
how the chat template, assistant response, and labels are created.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

DEFAULT_SAMPLE_PATH = Path("processed/router_train.jsonl")
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
MAX_SEQ_LENGTH = 2048


def load_sample(path: Path, index: int) -> dict:
    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()
    if not lines:
        raise RuntimeError(f"No entries found in {path}")
    if index < 0 or index >= len(lines):
        raise IndexError(f"Index {index} out of range (0..{len(lines)-1})")
    return json.loads(lines[index])


def print_debug(sample: dict) -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    messages = sample["messages"]
    context_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
    )
    response_text = messages[-1]["content"]
    if not response_text.endswith(tokenizer.eos_token):
        response_text = response_text + tokenizer.eos_token
    full_text = context_text + response_text

    full_tok = tokenizer(
        full_text,
        max_length=MAX_SEQ_LENGTH,
        truncation=True,
        padding=False,
    )
    context_tok = tokenizer(
        context_text,
        max_length=MAX_SEQ_LENGTH,
        truncation=True,
        padding=False,
    )

    labels = [-100] * len(full_tok["input_ids"])
    start_idx = min(len(context_tok["input_ids"]), len(labels))
    for idx in range(start_idx, len(labels)):
        labels[idx] = full_tok["input_ids"][idx]

    print("=== Context Text ===")
    print(context_text)
    print("\n=== Response Text ===")
    print(response_text)
    print("\n=== Full Tokens (input_ids) ===")
    print(full_tok["input_ids"])
    print("\n=== Labels (only response tokens should be >=0) ===")
    print(labels)
    print("\n=== Decoded context ===")
    print(tokenizer.decode(context_tok["input_ids"], skip_special_tokens=False))
    print("\n=== Decoded labels (masked to response) ===")
    label_tokens = [tok if tok != -100 else tokenizer.pad_token_id for tok in labels]
    print(tokenizer.decode(label_tokens, skip_special_tokens=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug the router tokenization pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_SAMPLE_PATH, help="Path to router JSONL data.")
    parser.add_argument("--index", type=int, default=2, help="Sample index to inspect.")
    args = parser.parse_args()

    sample = load_sample(args.data, args.index)
    print(f"Loaded sample id={sample.get('id')} index={args.index}")
    print_debug(sample)


if __name__ == "__main__":
    main()
