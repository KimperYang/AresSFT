"""
Single-turn OSS inference demo on tau-bench style training data.

- Loads one example from Salesforce/APIGen-MT-5k.
- Sends the system prompt + first human turn to the OSS backend.
- Prints the cleaned response, raw response (with thinking tags), parsed tool call, and OSS reasoning.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from datasets import load_dataset
from litellm import completion

from oss_utils import (
    OSS_PROVIDER_NAME,
    configure_oss_env,
    sanitize_messages_for_oss,
    strip_oss_reasoning,
    parse_oss_tool_call,
)
from tool_utils import ensure_function_tools


def build_single_turn(sample: Dict) -> tuple[List[Dict], List[Dict]]:
    """Return (messages, tools) for a single-turn call using the first human message."""
    tools_info = ensure_function_tools(json.loads(sample["tools"]))
    system_prompt = sample["system"]
    first_human = next(
        (conv["value"] for conv in sample["conversations"] if conv["from"] == "human"),
        "",
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": first_human},
    ]
    return messages, tools_info


def run_single_turn(
    index: int = 0,
    model: str | None = None,
    reasoning_effort: str | None = "low",
    temperature: float = 0.0,
    provider: str = OSS_PROVIDER_NAME,
) -> None:
    """Load one sample and call OSS once."""
    ds = load_dataset("Salesforce/APIGen-MT-5k", split="train")
    sample = ds[index]

    messages, tools_info = build_single_turn(sample)

    configure_oss_env()
    req_messages = sanitize_messages_for_oss(messages)

    extra_body = {}
    if reasoning_effort:
        extra_body["reasoning_effort"] = reasoning_effort
    resp = completion(
        messages=req_messages,
        model=model or os.getenv("OSS_OPENAI_MODEL", "openai/gpt-oss-20b"),
        custom_llm_provider="openai" if provider == OSS_PROVIDER_NAME else provider,
        tools=tools_info,
        temperature=temperature,
        extra_body=extra_body,
    )

    choice = resp.choices[0].message
    raw_content = choice.content or ""
    parsed_tool_call = parse_oss_tool_call(raw_content) if not choice.tool_calls else None
    cleaned, thinking = strip_oss_reasoning(raw_content)

    print("\n=== OSS single-turn demo ===")
    print(f"Sample index: {index}")
    print(f"System prompt len: {len(messages[0]['content'])}")
    print(f"User message: {messages[1]['content']}\n")
    print("Cleaned content:")
    print(cleaned or raw_content)
    print("\nRaw content:")
    print(raw_content)
    print("\nOSS reasoning:")
    print(thinking)
    if parsed_tool_call:
        print("\nParsed tool call:")
        print(parsed_tool_call)
    elif choice.tool_calls:
        print("\nTool calls from provider:")
        print(choice.tool_calls)


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-turn OSS inference demo.")
    parser.add_argument("--index", type=int, default=0, help="Dataset row index.")
    parser.add_argument("--model", type=str, default=None, help="Model id (defaults to OSS_OPENAI_MODEL).")
    parser.add_argument("--reasoning-effort", type=str, default="low", help="OSS reasoning_effort (low/medium/high).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--provider", type=str, default=OSS_PROVIDER_NAME, help="LLM provider id. Use 'oss' for OSS backend.")
    args = parser.parse_args()

    run_single_turn(
        index=args.index,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        temperature=args.temperature,
        provider=args.provider,
    )


if __name__ == "__main__":
    main()
