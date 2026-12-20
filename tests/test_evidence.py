"""Tests for deterministic evidence verification."""

from evidence import (
    TX_TYPE_SYNONYMS,
    excerpt_in_message,
    verify_catalog_entity_evidence,
    verify_code_token_evidence,
    verify_enum_evidence,
    verify_int_evidence,
    verify_text_evidence,
)


def test_excerpt_in_message_case_and_whitespace():
    msg = "Flood   in\nVillage X. We need 800 litres of water."
    assert excerpt_in_message("in village x", msg) is True
    assert excerpt_in_message("Village Y", msg) is False
    assert excerpt_in_message("", msg) is False
    assert excerpt_in_message(None, msg) is False


def test_verify_text_evidence_blocks_value_not_in_excerpt():
    msg = "Flood in Village X."
    assert verify_text_evidence("Village X", "in Village X", msg) is True
    # Original bug: excerpt is in message, but value does not match excerpt
    assert verify_text_evidence("Village Y", "in Village X", msg) is False


def test_verify_int_evidence_exact_token_and_commas():
    msg = "1,200 people affected in Sector 4. Need 1000 litres."
    assert verify_int_evidence(1200, "1,200 people", msg) is True
    assert verify_int_evidence(1000, "1000 litres", msg) is True
    # Prevent substring hallucination: 100 must NOT match 1000
    assert verify_int_evidence(100, "1000 litres", msg) is False
    # Prevent unrelated excerpt hallucination
    assert verify_int_evidence(500, "Sector 4", msg) is False


def test_verify_int_evidence_signed_damage_requires_cue():
    dmg_msg = "25 food packets damaged in WH01."
    assert verify_int_evidence(-25, "25 food packets damaged", dmg_msg, allow_signed_magnitude=True) is True
    assert verify_int_evidence(-25, "25 food packets damaged", dmg_msg, allow_signed_magnitude=False) is False

    neutral_msg = "25 food packets in WH01."
    assert verify_int_evidence(-25, "25 food packets", neutral_msg, allow_signed_magnitude=True) is False


def test_verify_enum_evidence_priority_is_strict():
    msg = "Severe flood in Village X, very urgent!"
    assert verify_enum_evidence("critical", "Severe flood", msg, ("critical", "high", "medium", "low")) is False
    assert verify_enum_evidence("high", "very urgent", msg, ("critical", "high", "medium", "low")) is False

    explicit = "Flood in Village X, priority is high."
    assert verify_enum_evidence("high", "priority is high", explicit, ("critical", "high", "medium", "low")) is True


def test_verify_enum_evidence_transaction_type_synonyms():
    msg = "50 water bottles were spoiled at WH01."
    assert verify_enum_evidence(
        "damage",
        "were spoiled",
        msg,
        ("restock", "damage", "adjustment"),
        synonyms=TX_TYPE_SYNONYMS,
    ) is True


def test_verify_code_token_evidence_word_boundaries():
    msg = "Use warehouse WH010 for storage."
    assert verify_code_token_evidence("WH01", "WH010", msg) is False
    assert verify_code_token_evidence("WH010", "WH010", msg) is True


def test_verify_catalog_entity_evidence():
    resources = [
        {"resource_code": "WATER", "resource_name": "Drinking Water"},
        {"resource_code": "FOOD", "resource_name": "Food Packets"},
    ]
    assert verify_catalog_entity_evidence(
        "WATER", "800 litres of drinking water", "Need 800 litres of drinking water",
        resources, "resource_code", ("resource_name",),
    ) is True
    assert verify_catalog_entity_evidence(
        "WATER", "need water", "We need water",
        resources, "resource_code", ("resource_name",),
    ) is True
    # Hallucinated match to unrelated word fails
    assert verify_catalog_entity_evidence(
        "WATER", "need blankets", "We need blankets",
        resources, "resource_code", ("resource_name",),
    ) is False
    # Non-existent catalog code fails even if text matches
    assert verify_catalog_entity_evidence(
        "TENT", "need tents", "We need tents",
        resources, "resource_code", ("resource_name",),
    ) is False
