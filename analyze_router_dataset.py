#!/usr/bin/env python3
"""
Inspect and optionally rebalance the router training data produced by
prepare_sft_dataset.py.

Features:
  * Print label distribution (low/medium/high) before and after filtering.
  * Drop "low quality" items via simple heuristics (history length, character
    count, duplicate histories, etc.).
  * Optionally downsample each label to the same count and save the resulting
    dataset as JSONL for downstream training.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


Label = str
Record = Dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze and rebalance processed/router_train.jsonl."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("processed/router_train.jsonl"),
        help="Path to the JSONL training data.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("processed/router_train.filtered.jsonl"),
        help="Where to save the filtered/balanced JSONL (only written if --write-output is set).",
    )
    parser.add_argument(
        "--write-output",
        action="store_true",
        help="Persist the filtered/balanced dataset to --output.",
    )
    parser.add_argument(
        "--min-history-lines",
        type=int,
        default=0,
        help="Drop samples whose user message has fewer lines than this.",
    )
    parser.add_argument(
        "--min-history-chars",
        type=int,
        default=0,
        help="Drop samples whose user message has fewer characters than this.",
    )
    parser.add_argument(
        "--max-history-lines",
        type=int,
        default=0,
        help="Drop samples whose user message exceeds this many lines (0 disables).",
    )
    parser.add_argument(
        "--max-history-chars",
        type=int,
        default=0,
        help="Drop samples whose user message exceeds this many characters (0 disables).",
    )
    parser.add_argument(
        "--require-tool-mention",
        action="store_true",
        help="Keep only samples whose conversation history references at least one 'Tool:' line.",
    )
    parser.add_argument(
        "--drop-duplicates",
        action="store_true",
        help="Remove exact-duplicate (history,label) pairs.",
    )
    parser.add_argument(
        "--balance",
        action="store_true",
        help="Downsample each label to the same count after filtering.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=13,
        help="Random seed used for balancing.",
    )
    return parser.parse_args()


def read_records(path: Path) -> List[Record]:
    if not path.exists():
        raise FileNotFoundError(path)
    records: List[Record] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    if not records:
        raise RuntimeError(f"No JSONL records found in {path}")
    return records


def extract_label(record: Record) -> Label:
    messages = record.get("messages") or []
    if not messages:
        return ""
    return (messages[-1].get("content") or "").strip().lower()


def extract_history(record: Record) -> str:
    messages = record.get("messages") or []
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return msg.get("content", "")
    return ""


def describe(stage: str, records: Iterable[Record]) -> Tuple[int, Counter]:
    records = list(records)
    counts = Counter()
    for record in records:
        counts[extract_label(record)] += 1
    total = len(records)
    print(f"\n=== {stage} ===")
    print(f"Total samples: {total}")
    for label in ("low", "medium", "high"):
        print(f"  {label:>6}: {counts.get(label, 0)}")
    return total, counts


def passes_filters(record: Record, args: argparse.Namespace) -> bool:
    history = extract_history(record)
    line_count = history.count("\n") + 1 if history else 0
    char_count = len(history)
    if args.min_history_lines and line_count < args.min_history_lines:
        return False
    if args.min_history_chars and char_count < args.min_history_chars:
        return False
    if args.max_history_lines and line_count > args.max_history_lines:
        return False
    if args.max_history_chars and char_count > args.max_history_chars:
        return False
    if args.require_tool_mention and "Tool:" not in history:
        return False
    return True


def filter_records(records: List[Record], args: argparse.Namespace) -> List[Record]:
    kept = [record for record in records if passes_filters(record, args)]
    if args.drop_duplicates:
        seen = set()
        deduped: List[Record] = []
        for record in kept:
            key = (extract_history(record), extract_label(record))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(record)
        kept = deduped
    return kept


def balance_records(records: List[Record], args: argparse.Namespace) -> List[Record]:
    counts = Counter(extract_label(record) for record in records)
    valid_labels = [lbl for lbl in ("low", "medium", "high") if counts.get(lbl)]
    if len(valid_labels) < 2:
        return records
    target = min(counts[lbl] for lbl in valid_labels)
    rng = random.Random(args.seed)
    grouped: Dict[Label, List[Record]] = {lbl: [] for lbl in valid_labels}
    for record in records:
        label = extract_label(record)
        if label in grouped:
            grouped[label].append(record)
    balanced: List[Record] = []
    for label, bucket in grouped.items():
        rng.shuffle(bucket)
        balanced.extend(bucket[:target])
    rng.shuffle(balanced)
    return balanced


def write_jsonl(path: Path, records: Iterable[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")


def main() -> None:
    args = parse_args()
    raw_records = read_records(args.input)
    describe("Original dataset", raw_records)

    filtered = filter_records(raw_records, args)
    describe("After filtering", filtered)

    final_records = filtered
    if args.balance:
        final_records = balance_records(filtered, args)
        describe("After balancing", final_records)

    if args.write_output:
        write_jsonl(args.output, final_records)
        print(f"\nWrote {len(final_records)} samples to {args.output}")


if __name__ == "__main__":
    main()
