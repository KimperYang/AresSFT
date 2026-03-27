#!/usr/bin/env python3
"""
Convert the labeled TBAMA conversations into chat-format SFT data for the
reasoning-effort router.

Each assistant or tool-call turn with a `minimal_reasoning_effort_needed`
label becomes a single training example consisting of:
 - system: router instruction
 - user: conversation history up to (but not including) the labeled turn
 - assistant: the gold reasoning effort (low/medium/high)
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

DEFAULT_ROUTER_INSTRUCTION = (
    "You are a reasoning-effort router for a customer-service agent. "
    "Given the conversation history so far (including user, assistant, tool calls, "
    "and tool observations), respond with the minimal reasoning effort the agent "
    "should request for the next action. Respond with exactly one token from: "
    "\"low\", \"medium\", \"high\"."
)


@dataclass
class Args:
    data_dir: Path
    train_output: Path
    eval_output: Path
    router_instruction_path: Path | None
    router_instruction_text: str | None
    eval_ratio: float
    seed: int
    max_samples: int | None


def parse_args() -> Args:
    parser = argparse.ArgumentParser(description="Prepare SFT data for the reasoning router.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("dataset"),
        help="Directory that contains per-sample JSON files.",
    )
    parser.add_argument(
        "--train-output",
        type=Path,
        default=Path("processed/router_train.jsonl"),
        help="Path to write the training split JSONL.",
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        default=Path("processed/router_eval.jsonl"),
        help="Path to write the evaluation split JSONL.",
    )
    parser.add_argument(
        "--router-instruction-path",
        type=Path,
        default=None,
        help="Optional path to a custom router instruction (system prompt).",
    )
    parser.add_argument(
        "--router-instruction-text",
        type=str,
        default=None,
        help="Literal router instruction. Overrides --router-instruction-path if provided.",
    )
    parser.add_argument(
        "--eval-ratio",
        type=float,
        default=0.02,
        help="Fraction of samples reserved for evaluation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=13,
        help="Random seed used for shuffling before splitting.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on the total number of emitted training examples (after shuffling).",
    )
    parsed = parser.parse_args()
    return Args(
        data_dir=parsed.data_dir,
        train_output=parsed.train_output,
        eval_output=parsed.eval_output,
        router_instruction_path=parsed.router_instruction_path,
        router_instruction_text=parsed.router_instruction_text,
        eval_ratio=parsed.eval_ratio,
        seed=parsed.seed,
        max_samples=parsed.max_samples,
    )


def load_router_instruction(args: Args) -> str:
    if args.router_instruction_text:
        return args.router_instruction_text.strip()
    if args.router_instruction_path:
        return args.router_instruction_path.read_text().strip()
    return DEFAULT_ROUTER_INSTRUCTION


def normalize_jsonish(text: str) -> str:
    """Return a stable representation even if the text is already JSON."""
    try:
        parsed = json.loads(text)
    except Exception:
        return text
    return json.dumps(parsed, sort_keys=True, ensure_ascii=False)


def render_turn(turn: Dict[str, Any]) -> str:
    role = turn.get("from", "")
    raw_value = turn.get("value", "")
    role_prefix = {
        "human": "User",
        "gpt": "Assistant",
        "function_call": "AssistantToolCall",
        "observation": "Tool",
    }.get(role, role or "Unknown")
    value = raw_value
    if role == "function_call":
        try:
            payload = json.loads(raw_value)
        except Exception:
            payload = None
        if isinstance(payload, dict):
            name = payload.get("name", "unknown_tool")
            arguments = payload.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    pass
            value = f"{name} arguments={json.dumps(arguments, sort_keys=True, ensure_ascii=False)}"
    elif role == "observation":
        value = normalize_jsonish(raw_value)
    return f"{role_prefix}: {value}".strip()


def format_history(conversations: Sequence[Dict[str, Any]], upto: int) -> str:
    history_lines = [render_turn(turn) for turn in conversations[:upto]]
    return "\n".join(history_lines).strip()


def iter_conversation_examples(
    sample_path: Path, sample: Dict[str, Any], router_instruction: str
) -> Iterable[Dict[str, Any]]:
    conversations: List[Dict[str, Any]] = sample.get("conversations", [])
    for idx, turn in enumerate(conversations):
        label = turn.get("minimal_reasoning_effort_needed")
        if not label:
            continue
        history = format_history(conversations, idx)
        if not history:
            continue
        record = {
            "id": f"{sample_path.stem}_turn_{idx}",
            "messages": [
                {"role": "system", "content": router_instruction},
                {"role": "user", "content": history},
                {"role": "assistant", "content": label},
            ],
            "metadata": {
                "source_file": str(sample_path),
                "turn_index": idx,
                "turn_role": turn.get("from"),
                "label_type": turn.get("label_type"),
            },
        }
        yield record


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")


def main() -> None:
    args = parse_args()
    router_instruction = load_router_instruction(args)
    sample_paths = sorted(args.data_dir.glob("*.json"))
    if not sample_paths:
        raise FileNotFoundError(f"No *.json files found in {args.data_dir}")

    all_records: List[Dict[str, Any]] = []
    for path in sample_paths:
        with path.open("r", encoding="utf-8") as f:
            sample = json.load(f)
        all_records.extend(iter_conversation_examples(path, sample, router_instruction))

    if not all_records:
        raise RuntimeError("No records with minimal_reasoning_effort_needed were found.")

    rng = random.Random(args.seed)
    rng.shuffle(all_records)
    if args.max_samples is not None:
        all_records = all_records[: args.max_samples]

    if args.eval_ratio <= 0 or len(all_records) <= 1:
        eval_size = 0
    else:
        eval_size = max(1, int(len(all_records) * args.eval_ratio))
        eval_size = min(eval_size, len(all_records) - 1)
    eval_records = all_records[:eval_size]
    train_records = all_records[eval_size:]

    write_jsonl(args.train_output, train_records)
    if eval_records:
        write_jsonl(args.eval_output, eval_records)
    else:
        args.eval_output.parent.mkdir(parents=True, exist_ok=True)
        args.eval_output.write_text("")

    print(
        f"Prepared {len(train_records)} train and {len(eval_records)} eval samples "
        f"({len(all_records)} total) from {len(sample_paths)} files."
    )


if __name__ == "__main__":
    main()
