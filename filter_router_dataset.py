#!/usr/bin/env python3
"""
Filter router training data by token length and report label distributions.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

from transformers import AutoTokenizer

DEFAULT_INPUT = Path("processed/router_train.jsonl")
DEFAULT_OUTPUT = Path("processed/router_train_4k.jsonl")
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")


def describe(records: List[Dict], title: str) -> Counter:
    counts = Counter()
    for rec in records:
        messages = rec.get("messages") or []
        for msg in messages:
            if msg.get("role") == "assistant":
                content = msg.get("content", "").strip().lower()
                if content in {"low", "medium", "high"}:
                    counts[content] += 1
                    break
    total = len(records)
    print(f"\n{title}")
    print(f"Total samples: {total}")
    for label in ("low", "medium", "high"):
        print(f"  {label:>6}: {counts.get(label, 0)}")
    return counts


def _strip_think_tags(text: str) -> str:
    stripped = (text or "").strip()
    if "<think>" in stripped or "</think>" in stripped:
        stripped = stripped.replace("<think>", "").replace("</think>", "").strip()
    return stripped


def build_response_text(thinking: str, label: str, eos_token: str) -> str:
    thinking_clean = _strip_think_tags(thinking)
    label_clean = (label or "").strip()
    response = f"<think>\n{thinking_clean}\n</think>\n\n{label_clean}"
    if not response.endswith(eos_token):
        response = response + eos_token
    return response


def should_keep(record: Dict, tokenizer, max_tokens: int, include_thinking: bool) -> bool:
    messages = record.get("messages") or []
    if include_thinking:
        if len(messages) < 2 or messages[-1].get("role") != "assistant":
            return False
        context_text = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
        )
        label_text = messages[-1].get("content", "")
        thinking = record.get("thinking", "")
        response_text = build_response_text(thinking, label_text, tokenizer.eos_token)
        text = context_text + response_text
    else:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
    tokens = tokenizer(
        text,
        truncation=False,
        padding=False,
    )["input_ids"]
    return len(tokens) <= max_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter router dataset by token length.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input JSONL data path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Filtered JSONL output path.")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Maximum allowed token length.")
    parser.add_argument(
        "--include-thinking",
        action="store_true",
        help="Include <think> thinking content when computing token length.",
    )
    args = parser.parse_args()

    records = load_jsonl(args.input)
    describe(records, "Before filtering")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kept = [rec for rec in records if should_keep(rec, tokenizer, args.max_tokens, args.include_thinking)]
    describe(kept, "After filtering")

    save_jsonl(args.output, kept)
    print(f"\nSaved {len(kept)} examples to {args.output}")


if __name__ == "__main__":
    main()
