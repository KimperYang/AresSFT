"""Azure OpenAI helper mirroring tau-bench behavior."""

from __future__ import annotations

import os

DEFAULT_AZURE_API_VERSION = "2024-02-01"

AZURE_OPENAI_ENDPOINT_ENV = "AZURE_OPENAI_ENDPOINT"
AZURE_OPENAI_KEY_ENV = "AZURE_OPENAI_API_KEY"
AZURE_OPENAI_VERSION_ENV = "AZURE_OPENAI_API_VERSION"


def configure_azure_openai_env() -> None:
    """
    Normalize Azure OpenAI environment variables so litellm can pick them up.
    """
    endpoint = os.getenv(AZURE_OPENAI_ENDPOINT_ENV)
    key = os.getenv(AZURE_OPENAI_KEY_ENV)
    version = os.getenv(AZURE_OPENAI_VERSION_ENV, DEFAULT_AZURE_API_VERSION)

    if endpoint:
        os.environ.setdefault("AZURE_API_BASE", endpoint)
        os.environ.setdefault("AZURE_API_TYPE", "azure")
    if key:
        os.environ.setdefault("AZURE_API_KEY", key)
    if endpoint or key:
        os.environ.setdefault("AZURE_API_VERSION", version)
