"""OSS OpenAI-compatible chat helpers (mirrors tau-bench implementation)."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Tuple

from openai import OpenAI

THINK_START_TOKEN = "<|channel|>analysis<|message|>"
THINK_END_TOKEN = "<|end|><|start|>assistant<|channel|>final<|message|>"

OSS_PROVIDER_NAME = "oss"
OSS_BASE_URL_ENV = "OSS_OPENAI_BASE_URL"
OSS_API_KEY_ENV = "OSS_OPENAI_API_KEY"
OSS_TIMEOUT_ENV = "OSS_OPENAI_TIMEOUT"
OSS_MODEL_ENV = "OSS_OPENAI_MODEL"
DEFAULT_OSS_MODEL = "openai/gpt-oss-20b"


def configure_oss_env() -> None:
    """
    Normalize OSS sglang OpenAI-compatible settings so openai/litellm clients can reach the backend.
    """
    base_url = os.getenv(OSS_BASE_URL_ENV)
    api_key = os.getenv(OSS_API_KEY_ENV, "EMPTY")
    timeout = os.getenv(OSS_TIMEOUT_ENV)

    if base_url:
        os.environ.setdefault("LITELLM_API_BASE", base_url)
        os.environ.setdefault("OPENAI_API_BASE", base_url)
        os.environ.setdefault("OPENAI_BASE_URL", base_url)
    if api_key:
        os.environ.setdefault("OPENAI_API_KEY", api_key)
        os.environ.setdefault("LITELLM_API_KEY", api_key)
    if timeout:
        os.environ.setdefault("LITELLM_REQUEST_TIMEOUT", timeout)


def strip_oss_reasoning(content: str) -> Tuple[str, str]:
    """
    Remove reasoning tokens from OSS responses. Returns (final_content, thinking_trace).
    """
    if not content:
        return "", ""

    reasoning_raw = ""
    final_raw = content

    if THINK_START_TOKEN in content:
        after_start = content.split(THINK_START_TOKEN, 1)[1]
        if "<|end|>" in after_start:
            reasoning_raw, final_raw = after_start.split("<|end|>", 1)
        else:
            reasoning_raw = after_start
            final_raw = ""

    # Extract final message body from the last <|message|> segment, stopping at <|call|> or <|end|>.
    msg_idx = content.rfind("<|message|>")
    if msg_idx != -1:
        after_msg = content[msg_idx + len("<|message|>") :]
        if "<|call|>" in after_msg:
            final_raw = after_msg.split("<|call|>", 1)[0]
        elif "<|end|>" in after_msg:
            final_raw = after_msg.split("<|end|>", 1)[0]
        else:
            final_raw = after_msg

    # Clean up tags.
    reasoning = re.sub(r"<\|.*?\|>", "", reasoning_raw).strip()
    final = re.sub(r"<\|.*?\|>", "", final_raw).strip()
    return final, reasoning


def sanitize_messages_for_oss(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Remove channel/thinking tokens from any message content before sending to the OSS backend.
    """

    def _remove_all_tags(text: str) -> str:
        # Remove any <|...|> style tags defensively.
        return re.sub(r"<\|.*?\|>", "", text)

    sanitized: list[dict] = []
    for msg in messages:
        new_msg = dict(msg)
        content = new_msg.get("content")
        if isinstance(content, str):
            cleaned, _ = strip_oss_reasoning(content)
            cleaned = _remove_all_tags(cleaned)
            fallback = _remove_all_tags(content)
            new_msg["content"] = cleaned if cleaned else fallback
        sanitized.append(new_msg)
    return sanitized


def parse_oss_tool_call(text: str) -> Dict[str, Any] | None:
    """
    Parse sglang-style ad-hoc tool call text like:
    \"assistantcommentary to=functions.find_user_id_by_email json{\"email\": \"...\"}\"
    or with channel tags, e.g.
    \"<|channel|>commentary to=google search <|message|>{\"query\": \"...\"}\"
    """
    # Find the last occurrence of "to=" (handles multiple segments).
    to_idx = text.rfind("to=")
    if to_idx == -1:
        return None
    after_to = text[to_idx + 3 :]
    # Take everything until whitespace or "<|" marker.
    func_segment = after_to.split("<|", 1)[0].strip()
    # Use the first token after to= and strip any trailing JSON or dots.
    func_token = func_segment.split()[0] if func_segment else ""
    func_token = func_token.split("{", 1)[0]
    if not func_token:
        return None
    func = func_token.split(".")[-1]

    # Find first '{' after to= and parse balanced braces.
    start = text.find("{", to_idx)
    if start == -1:
        return None
    brace = 0
    end_idx = None
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace == 0:
                end_idx = i + 1
                break
    if end_idx is None:
        return None
    json_blob = text[start:end_idx]
    try:
        args = json.loads(json_blob)
    except Exception:
        return None
    return {
        "id": "oss-tool-call",
        "type": "function",
        "function": {
            "name": func,
            "arguments": json.dumps(args),
        },
    }


def call_oss_chat(
    messages: List[Dict[str, Any]],
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    temperature: float = 0.0,
    tools: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """
    Make a chat.completions call to an OSS backend and return parsed response details.
    """
    configure_oss_env()
    model_name = model or os.getenv(OSS_MODEL_ENV, DEFAULT_OSS_MODEL)
    base_url = os.getenv(OSS_BASE_URL_ENV, os.getenv("OPENAI_BASE_URL"))
    api_key = os.getenv(OSS_API_KEY_ENV, os.getenv("OPENAI_API_KEY", "EMPTY"))
    client = OpenAI(base_url=base_url, api_key=api_key)

    req_messages = sanitize_messages_for_oss(messages)
    extra_body: Dict[str, Any] = {
        "skip_special_tokens": False,
        "max_completion_tokens": 4096,
    }
    if reasoning_effort:
        extra_body["reasoning_effort"] = reasoning_effort

    resp = client.chat.completions.create(
        model=model_name,
        messages=req_messages,
        temperature=temperature,
        tools=tools,
        extra_body=extra_body,
    )
    message = resp.choices[0].message
    raw_content = message.content or ""
    cleaned, thinking = strip_oss_reasoning(raw_content)
    tool_call = parse_oss_tool_call(raw_content) if not message.tool_calls else None

    return {
        "raw_content": raw_content,
        "content": cleaned or raw_content,
        "oss_reasoning": thinking,
        "tool_call": tool_call,
        "response_message": message,
    }


if __name__ == "__main__":
    demo_messages = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Say hello and explain what OSS reasoning tags are."},
    ]
    result = call_oss_chat(demo_messages)
    print("Final content:", result["content"])
    print("OSS reasoning:", result["oss_reasoning"])
    if result["tool_call"]:
        print("Parsed tool call:", result["tool_call"])
