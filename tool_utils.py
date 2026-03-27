"""Helper utilities for tool schema normalization."""

from __future__ import annotations

from typing import Any, Dict, List


def ensure_function_tools(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Make sure each tool definition follows the OpenAI function-calling schema.
    Dataset entries sometimes omit the {"type": "function"} wrapper.
    """
    formatted: List[Dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and "function" in tool:
            formatted.append(tool)
            continue
        formatted.append({"type": "function", "function": tool})
    return formatted
