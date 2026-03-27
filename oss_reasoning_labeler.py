"""
Multi-effort OSS inference and minimal reasoning-effort labeling for one dataset sample.

For each agent turn (assistant response or tool call) in the conversation, we:
- Query the OSS model three times (low/medium/high reasoning_effort) with identical context.
- Compare each response to the gold action using GPT-5 (Azure) as a judge.
- Record the lowest effort whose response matches the gold; default to "high" if none match.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset
from litellm import completion
from tqdm import tqdm

from azure_utils import configure_azure_openai_env
from oss_utils import call_oss_chat, configure_oss_env, parse_oss_tool_call
from tool_utils import ensure_function_tools

REASONING_LEVELS = ["low", "medium", "high"]


def format_function_call_string(name: str, arguments: Any) -> str:
    """Return a normalized textual representation of a tool call."""
    if isinstance(arguments, str):
        try:
            arguments_obj = json.loads(arguments)
        except Exception:
            arguments_obj = arguments
    else:
        arguments_obj = arguments
    args_text = json.dumps(arguments_obj, sort_keys=True)
    return f"FUNCTION_CALL name={name} arguments={args_text}"


def call_oss_with_effort(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    effort: str,
    *,
    model: str | None,
    temperature: float,
    label_type: str,
) -> Dict[str, Any]:
    """Invoke the OSS model once and capture the assistant text or parsed tool call."""
    configure_oss_env()
    result = call_oss_chat(
        messages,
        model=model,
        reasoning_effort=effort,
        temperature=temperature,
        tools=tools,
    )
    tool = _extract_tool_call(result)
    candidate_type = "function_call" if tool else "assistant"
    payload: Dict[str, Any] = {"type": candidate_type}
    if tool:
        payload["tool_call"] = tool
    if result.get("content"):
        payload["text"] = result["content"]
    return payload


def _extract_tool_call(result: Dict[str, Any]) -> Dict[str, Any] | None:
    """Return a parsed tool call (name + JSON arguments) from a call_oss_chat result."""
    message = result.get("response_message")
    tool_call = None
    if message and getattr(message, "tool_calls", None):
        tool_call = message.tool_calls[0]
    elif result.get("tool_call"):
        tool_call = result["tool_call"]
    if not tool_call:
        parsed = parse_oss_tool_call(result.get("raw_content", ""))
        tool_call = parsed
    if not tool_call:
        return None
    func = tool_call.get("function", {})
    raw_args = func.get("arguments", {})
    try:
        args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except Exception:
        args_obj = raw_args
    return {"name": func.get("name", ""), "arguments": args_obj}


def parse_json_from_text(text: str) -> Dict[str, Any]:
    """Extract a JSON object from an LLM response."""
    text = (text or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        pass
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            part = part.strip()
            if not part:
                continue
            try:
                return json.loads(part)
            except Exception:
                continue
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}
    return {}


def judge_with_gpt5(gold: Dict[str, Any], candidates: Dict[str, Dict[str, Any]], guidelines: str) -> Dict[str, bool]:
    """Ask GPT-5 (Azure) which candidate responses match the gold action."""
    configure_azure_openai_env()
    label_type = gold.get("type")
    if label_type == "function_call":
        system_prompt = (
            "You are a strict evaluator of tool/function calls for an airline agent.\n"
            "Mark a candidate as correct only if it issues the same function name with equivalent arguments (order-insensitive JSON).\n"
            "Respond with JSON: {\"low\": bool, \"medium\": bool, \"high\": bool}."
        )
        gold_desc = json.dumps(
            {"name": gold.get("name", ""), "arguments": gold.get("arguments", {})},
            sort_keys=True,
        )
    else:
        system_prompt = (
            "You are a strict evaluator of airline agent responses.\n"
            "Mark a candidate as correct only if it conveys the same meaning as the gold response, or it follows the agent guidelines although not the same as the golden response.\n"
            f"Agent guidelines:\n {guidelines}.\n"
            "Respond with JSON: {\"low\": bool, \"medium\": bool, \"high\": bool}."
        )
        gold_desc = gold.get("text", "")

    def _candidate_block(level: str) -> str:
        entry = candidates.get(level, {}) or {}
        entry_type = entry.get("type")
        if label_type == "function_call":
            if entry_type != "function_call":
                return f"TYPE_MISMATCH: {entry_type or 'assistant'}"
            return json.dumps(entry.get("tool_call", {}), sort_keys=True)
        if entry_type != "assistant":
            return f"TYPE_MISMATCH: {entry_type or 'function_call'}"
        return entry.get("text", "")

    user_prompt = (
        f"Gold:\n{gold_desc}\n\n"
        f"Candidate LOW:\n{_candidate_block('low')}\n\n"
        f"Candidate MEDIUM:\n{_candidate_block('medium')}\n\n"
        f"Candidate HIGH:\n{_candidate_block('high')}\n\n"
        "Return only JSON with keys low, medium, high."
    )
    res = completion(
        model="gpt-5",
        custom_llm_provider="azure",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = res.choices[0].message.content or ""
    parsed = parse_json_from_text(raw)
    return {level: bool(parsed.get(level, False)) for level in REASONING_LEVELS}


def determine_minimal_effort(flags: Dict[str, bool]) -> str:
    """Return the lowest reasoning effort marked correct; default to 'high'."""
    for level in REASONING_LEVELS:
        if flags.get(level):
            return level
    return "high"


def process_sample(
    sample: Dict[str, Any],
    index: int,
    *,
    model: str | None,
    temperature: float,
) -> Dict[str, Any]:
    """Process one dataset sample and label each agent turn."""
    tools = ensure_function_tools(json.loads(sample["tools"]))

    messages: List[Dict[str, Any]] = [{"role": "system", "content": sample["system"]}]
    pending_tool_call: Dict[str, str] | None = None
    tool_call_counter = 0
    turn_labels: List[Dict[str, Any]] = []
    skip_next_observation = False

    for turn_idx, turn in enumerate(sample["conversations"]):
        role = turn["from"]
        value = turn["value"]

        if role == "human":
            messages.append({"role": "user", "content": value})
            continue

        if role == "observation":
            if skip_next_observation:
                skip_next_observation = False
                continue
            if pending_tool_call:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": pending_tool_call["id"],
                        "name": pending_tool_call["name"],
                        "content": value,
                    }
                )
                pending_tool_call = None
            else:
                messages.append({"role": "tool", "content": value})
            continue

        if role not in {"gpt", "function_call"}:
            continue

        call_payload: Dict[str, Any] | None = None
        if role == "gpt":
            label_type = "assistant"
            gold_repr = {"type": label_type, "text": value}
        else:
            label_type = "function_call"
            call_payload = json.loads(value)
            if call_payload.get("name") == "think":
                skip_next_observation = True
                continue
            gold_repr = {
                "type": label_type,
                "name": call_payload.get("name", ""),
                "arguments": call_payload.get("arguments", {}),
                "text": format_function_call_string(
                    call_payload.get("name", ""),
                    call_payload.get("arguments", {}),
                ),
            }

        candidate_responses: Dict[str, Dict[str, Any]] = {}
        for effort in REASONING_LEVELS:
            candidate_responses[effort] = call_oss_with_effort(
                messages,
                tools,
                effort,
                model=model,
                temperature=temperature,
                label_type=label_type,
            )

        eval_flags = judge_with_gpt5(gold_repr, candidate_responses, sample["system"])
        for level in REASONING_LEVELS:
            entry = candidate_responses.get(level, {}) or {}
            if entry.get("type") != label_type:
                eval_flags[level] = False
        minimal_effort = determine_minimal_effort(eval_flags)
        turn_labels.append(
            {
                "turn_index": turn_idx,
                "turn_role": role,
                "label_type": label_type,
                "gold_response": gold_repr,
                "candidate_responses": candidate_responses,
                "evaluation": eval_flags,
                "minimal_reasoning_effort_needed": minimal_effort,
            }
        )

        if role == "gpt":
            messages.append({"role": "assistant", "content": value})
        else:
            assert call_payload is not None
            tool_call_id = f"call_{tool_call_counter}"
            tool_call_counter += 1
            assistant_msg = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": call_payload.get("name", ""),
                            "arguments": json.dumps(call_payload.get("arguments", {})),
                        },
                    }
                ],
            }
            messages.append(assistant_msg)
            pending_tool_call = {"id": tool_call_id, "name": call_payload.get("name", "")}

    updated_conversations = _attach_labels_to_conversations(
        sample["conversations"],
        turn_labels,
    )
    return {
        "sample_index": index,
        "turn_labels": turn_labels,
        "conversations": updated_conversations,
        "system": sample["system"],
        "tools": sample["tools"],
    }


def _attach_labels_to_conversations(
    conversations: List[Dict[str, Any]],
    turn_labels: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return a copy of conversations with labels attached to agent/tool turns."""
    label_lookup: Dict[int, Dict[str, Any]] = {
        item["turn_index"]: item for item in turn_labels
    }
    updated: List[Dict[str, Any]] = []
    for idx, turn in enumerate(conversations):
        entry = dict(turn)
        if idx in label_lookup:
            label_info = label_lookup[idx]
            entry["minimal_reasoning_effort_needed"] = label_info["minimal_reasoning_effort_needed"]
            entry["label_type"] = label_info["label_type"]
        updated.append(entry)
    return updated


def process_dataset_split(
    ds,
    *,
    output_dir: str,
    model: str | None,
    temperature: float,
    start_index: int,
    end_index: int | None,
) -> None:
    """Process every sample in the dataset and dump annotated outputs."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    total = len(ds)
    hi = total if end_index is None else min(end_index, total)
    lo = max(0, start_index)
    if lo >= hi:
        print(f"Requested range [{lo}, {hi}) is empty within dataset size {total}.")
        return
    pending_indices = [
        idx for idx in range(lo, hi) if not (out_path / f"sample_{idx:05d}.json").exists()
    ]
    if not pending_indices:
        print(f"Range [{lo}, {hi}) already completed in {out_path}. Nothing to do.")
        return
    for idx in tqdm(pending_indices, desc="Labeling samples"):
        try:
            _process_and_dump(
                ds[idx],
                idx,
                str(out_path),
                model,
                temperature,
            )
        except Exception as exc:
            tqdm.write(f"[skip] sample {idx}: {exc}")


def _process_and_dump(sample: Dict[str, Any], idx: int, out_dir: str, model: str | None, temperature: float) -> None:
    result = process_sample(
        sample,
        idx,
        model=model,
        temperature=temperature,
    )
    payload = {
        "system": result["system"],
        "tools": result["tools"],
        "conversations": result["conversations"],
        "turn_labels": result["turn_labels"],
    }
    out_path = Path(out_dir)
    target_file = out_path / f"sample_{idx:05d}.json"
    with target_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Label minimal reasoning effort using OSS multi-effort inference.")
    parser.add_argument("--index", type=int, default=0, help="Dataset row index to preview (used when --output-dir is unset).")
    parser.add_argument("--model", type=str, default="openai/gpt-oss-20b", help="OSS model name (defaults to OSS_OPENAI_MODEL).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for OSS calls.")
    parser.add_argument("--output-dir", type=str, default="dataset", help="If set, annotate the entire training split and dump files into this directory.")
    parser.add_argument("--start-index", type=int, default=0, help="Start index (inclusive) for range processing when using --output-dir.")
    parser.add_argument("--end-index", type=int, default=None, help="End index (exclusive) for range processing when using --output-dir.")
    args = parser.parse_args()

    dataset = load_dataset("Salesforce/APIGen-MT-5k", split="train")

    if args.output_dir:
        process_dataset_split(
            dataset,
            output_dir=args.output_dir,
            model=args.model,
            temperature=args.temperature,
            start_index=args.start_index,
            end_index=args.end_index,
        )
        return

    # sample = dataset[args.index]
    # result = process_sample(
    #     sample,
    #     args.index,
    #     model=args.model,
    #     temperature=args.temperature,
    # )
    # print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
