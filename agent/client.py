"""Anthropic SDK 封装"""

import anthropic
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL, MAX_TOKENS

_client = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _client


def chat(
    messages: list[dict],
    system: str = "",
    tools: list[dict] | None = None,
) -> anthropic.types.Message:
    client = get_client()
    kwargs = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system
    if tools:
        kwargs["tools"] = tools
    return client.messages.create(**kwargs)


def stream_chat(
    messages: list[dict],
    system: str = "",
    tools: list[dict] | None = None,
):
    client = get_client()
    kwargs = {
        "model": ANTHROPIC_MODEL,
        "max_tokens": MAX_TOKENS,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system
    if tools:
        kwargs["tools"] = tools
    return client.messages.stream(**kwargs)
