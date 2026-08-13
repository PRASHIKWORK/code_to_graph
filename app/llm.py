from __future__ import annotations

from typing import Any

import httpx
from langchain_openai import ChatOpenAI

from app.config import LOCAL_LLM_API_KEY, LOCAL_LLM_BASE_URL, LOCAL_LLM_MODEL, LOCAL_LLM_TIMEOUT_S


class LocalOpenAIModel(ChatOpenAI):
    """ChatOpenAI adapter for an internal OpenAI-compatible endpoint."""

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)

        if "messages" in payload:
            for message in payload["messages"]:
                content = message.get("content")
                if isinstance(content, list):
                    text_parts = [
                        item.get("text", "") if isinstance(item, dict) else str(item)
                        for item in content
                    ]
                    content = "\n".join(text_parts).strip()
                if message.get("role") == "tool" and (not content or str(content).strip() == ""):
                    content = "Tool executed successfully with no output."
                if content is not None:
                    message["content"] = str(content)

        return payload


def build_llm() -> LocalOpenAIModel:
    return LocalOpenAIModel(
        model=LOCAL_LLM_MODEL,
        base_url=LOCAL_LLM_BASE_URL,
        api_key=LOCAL_LLM_API_KEY,
        temperature=0,
        timeout=LOCAL_LLM_TIMEOUT_S,
        http_client=httpx.Client(trust_env=False, proxy=None),
        default_headers={"accept": "application/json", "Content-Type": "application/json"},
    )
