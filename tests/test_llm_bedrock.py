"""Tests for Amazon Bedrock extractor provider toggle and status checks."""

import sys
import types

from llm import BedrockStructuredExtractor, get_default_extractor, get_llm_status
from schemas import IntentClassification


def test_bedrock_extractor_uses_chat_bedrock_converse(monkeypatch):
    captured = {}

    class FakeStructured:
        def invoke(self, prompt):
            captured["prompt"] = prompt
            return {"intent": "view_inventory"}

    class FakeChatBedrockConverse:
        def __init__(self, model, region_name, temperature):
            captured["model"] = model
            captured["region_name"] = region_name
            captured["temperature"] = temperature

        def with_structured_output(self, schema):
            captured["schema"] = schema
            return FakeStructured()

    fake_mod = types.ModuleType("langchain_aws")
    fake_mod.ChatBedrockConverse = FakeChatBedrockConverse
    monkeypatch.setitem(sys.modules, "langchain_aws", fake_mod)

    ext = BedrockStructuredExtractor(
        model_id="apac.amazon.nova-lite-v1:0",
        region_name="ap-south-1",
        temperature=0,
    )
    out = ext.extract(IntentClassification, "Show inventory")
    assert isinstance(out, IntentClassification)
    assert out.intent == "view_inventory"
    assert captured["model"] == "apac.amazon.nova-lite-v1:0"
    assert captured["region_name"] == "ap-south-1"
    assert captured["schema"] is IntentClassification

    status = get_llm_status("bedrock")
    assert status["configured"] is True
    assert status["provider"] == "bedrock"

    default_ext = get_default_extractor("bedrock")
    assert isinstance(default_ext, BedrockStructuredExtractor)
