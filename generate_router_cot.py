#!/usr/bin/env python3
"""
Generate chain-of-thought rationales for router training samples using Azure GPT-5.

Each input JSONL record is expected to have:
- messages[?]: role=system (router instruction)
- messages[?]: role=user (conversation history)
- messages[?]: role=assistant (gold label: low/medium/high)

The output adds a top-level "thinking" field with the generated rationale.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Tuple

from litellm import completion
from tqdm import tqdm

from azure_utils import configure_azure_openai_env


DEFAULT_MODEL = "gpt-4o"


@dataclass
class Args:
    input_path: Path
    output_path: Path
    prompt_path: Path
    model: str
    max_samples: int
    concurrency: int
    # temperature: float
    # max_tokens: int
    max_retries: int


def parse_args() -> Args:
    parser = argparse.ArgumentParser(description="Generate CoT thinking for router training samples.")
    parser.add_argument(
        "--input",
        dest="input_path",
        type=Path,
        default=Path("processed/router_eval.jsonl"),
        help="Input JSONL of router training data.",
    )
    parser.add_argument(
        "--output",
        dest="output_path",
        type=Path,
        default=Path("processed/router_eval_cot.jsonl"),
        help="Output JSONL with added thinking field.",
    )
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=Path("prompt/router_thinking_system.txt"),
        help="System prompt for the thinking generator.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Azure OpenAI model/deployment name.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Max number of samples to process. Use <=0 to process all.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Number of concurrent requests.",
    )
    # parser.add_argument(
    #     "--temperature",
    #     type=float,
    #     default=0.2,
    #     help="Sampling temperature for the thinking model.",
    # )
    # parser.add_argument(
    #     "--max-tokens",
    #     type=int,
    #     default=256,
    #     help="Max tokens to generate for the thinking field.",
    # )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=8,
        help="Retry count for failed requests.",
    )
    parsed = parser.parse_args()
    return Args(
        input_path=parsed.input_path,
        output_path=parsed.output_path,
        prompt_path=parsed.prompt_path,
        model=parsed.model,
        max_samples=parsed.max_samples,
        concurrency=max(parsed.concurrency, 1),
        # temperature=parsed.temperature,
        # max_tokens=parsed.max_tokens,
        max_retries=max(parsed.max_retries, 1),
    )


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def parse_json_from_text(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        pass
    if "```" in text:
        for part in text.split("```"):
            part = part.strip()
            if not part:
                continue
            try:
                return json.loads(part)
            except Exception:
                continue
    return {}


def extract_context(record: Dict[str, Any]) -> Tuple[str, str]:
    messages = record.get("messages", [])
    history = ""
    label = ""
    for message in messages:
        if message.get("role") == "user" and not history:
            history = message.get("content", "")
    for message in reversed(messages):
        if message.get("role") == "assistant":
            label = message.get("content", "")
            break
    if not history or not label:
        raise ValueError("Missing conversation history or label in record.")
    return history, label


def load_guidance(record: Dict[str, Any], cache: Dict[Path, str], lock: Lock) -> str:
    metadata = record.get("metadata", {}) or {}
    source_file = metadata.get("source_file")
    if not source_file:
        return ""
    path = Path(source_file)
    if not path.is_absolute():
        path = Path.cwd() / path
    with lock:
        cached = cache.get(path)
        if cached is not None:
            return cached
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        system_text = payload.get("system", "")
    except Exception:
        system_text = ""
    with lock:
        cache[path] = system_text
    return system_text


def build_user_prompt(history: str, guidance: str, label: str) -> str:
    guidance_block = guidance.strip()
    if guidance_block:
        return (
            f"Assistant guidance:\n{guidance_block}\n\n"
            f"Conversation history:\n{history}\n\n"
            f"Minimal reasoning effort label: {label}"
        )
    return f"Conversation history:\n{history}\n\nMinimal reasoning effort label: {label}"


def generate_thinking(
    record: Dict[str, Any],
    system_prompt: str,
    args: Args,
    guidance_cache: Dict[Path, str],
    guidance_lock: Lock,
) -> str:
    history, label = extract_context(record)
    guidance = load_guidance(record, guidance_cache, guidance_lock)
    user_prompt = build_user_prompt(history, guidance, label)
    last_error: Exception | None = None
    for attempt in range(args.max_retries):
        try:
            response = completion(
                model=args.model,
                custom_llm_provider="azure",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                # temperature=args.temperature,
                # max_tokens=args.max_tokens,
            )
            raw = response.choices[0].message.content or ""
            parsed = parse_json_from_text(raw)
            thinking = (parsed.get("thinking") or raw).strip()
            if thinking:
                return thinking
        except Exception as exc:
            last_error = exc
            # backoff = 0.5 * (2**attempt) + random.uniform(0, 0.25)
            backoff = 20.0
            time.sleep(backoff)
    raise RuntimeError(f"Failed to generate thinking after retries: {last_error}")


def main() -> None:
    args = parse_args()
    configure_azure_openai_env()
    system_prompt = args.prompt_path.read_text(encoding="utf-8").strip()
    records = load_jsonl(args.input_path)
    if not records:
        raise RuntimeError(f"No records found in {args.input_path}")

    if args.max_samples <= 0:
        subset = records
    else:
        subset = records[: args.max_samples]

    results: Dict[int, str] = {}
    guidance_cache: Dict[Path, str] = {}
    guidance_lock = Lock()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {
            executor.submit(
                generate_thinking, record, system_prompt, args, guidance_cache, guidance_lock
            ): idx
            for idx, record in enumerate(subset)
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Generating"):
            idx = futures[future]
            results[idx] = future.result()

    output_records: List[Dict[str, Any]] = []
    for idx, record in enumerate(subset):
        enriched = dict(record)
        enriched["thinking"] = results.get(idx, "")
        output_records.append(enriched)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as f:
        for record in output_records:
            json.dump(record, f)
            f.write("\n")


if __name__ == "__main__":
    main()
