"""LLM extraction interface with Amazon Bedrock and Google Gemini implementations."""

from __future__ import annotations

import os
from typing import Any, Protocol, Type, TypeVar

from pydantic import BaseModel

from config import (
    BEDROCK_MODEL_ID,
    BEDROCK_REGION,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_TEMPERATURE,
    LLM_PROVIDER,
)

T = TypeVar("T", bound=BaseModel)


class StructuredExtractor(Protocol):
    """Protocol for structured LLM extraction (easily mocked in tests)."""

    def extract(self, schema: Type[T], prompt: str) -> T:
        ...


class GeminiStructuredExtractor:
    """Structured extractor backed by Google Gemini (ChatGoogleGenerativeAI)."""

    provider = "gemini"

    def __init__(
        self,
        model_name: str = DEFAULT_GEMINI_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.model_name = model_name
        self.temperature = temperature
        self._model = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=temperature,
        )

    def extract(self, schema: Type[T], prompt: str) -> T:
        structured = self._model.with_structured_output(schema)
        result = structured.invoke(prompt)
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)


class BedrockStructuredExtractor:
    """Structured extractor backed by Amazon Bedrock (ChatBedrockConverse)."""

    provider = "bedrock"

    def __init__(
        self,
        model_id: str = BEDROCK_MODEL_ID,
        region_name: str = BEDROCK_REGION,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        from langchain_aws import ChatBedrockConverse

        self.model_name = model_id
        self.model_id = model_id
        self.region_name = region_name
        self.temperature = temperature
        self._model = ChatBedrockConverse(
            model=model_id,
            region_name=region_name,
            temperature=temperature,
        )

    def extract(self, schema: Type[T], prompt: str) -> T:
        structured = self._model.with_structured_output(schema)
        result = structured.invoke(prompt)
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)


def get_llm_status(provider: str | None = None) -> dict[str, Any]:
    """Return non-secret status information for the active LLM provider."""
    active = (provider if provider is not None else LLM_PROVIDER).strip().lower()
    if active == "bedrock":
        try:
            import langchain_aws  # noqa: F401
        except ImportError:
            return {
                "configured": False,
                "provider": "bedrock",
                "model": BEDROCK_MODEL_ID,
                "region": BEDROCK_REGION,
                "message": "langchain-aws is not installed. Run `uv add langchain-aws`.",
            }
        return {
            "configured": True,
            "provider": "bedrock",
            "model": BEDROCK_MODEL_ID,
            "region": BEDROCK_REGION,
            "message": f"Amazon Bedrock ({BEDROCK_MODEL_ID} in {BEDROCK_REGION})",
        }

    has_key = bool(os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
    return {
        "configured": has_key,
        "provider": "gemini",
        "model": DEFAULT_GEMINI_MODEL,
        "region": None,
        "message": (
            f"Google Gemini ({DEFAULT_GEMINI_MODEL})"
            if has_key
            else "No GOOGLE_API_KEY detected in .env."
        ),
    }


def get_default_extractor(provider: str | None = None) -> StructuredExtractor:
    """Instantiate the configured structured extractor (Bedrock or Gemini)."""
    active = (provider if provider is not None else LLM_PROVIDER).strip().lower()
    if active == "bedrock":
        return BedrockStructuredExtractor()
    return GeminiStructuredExtractor()
