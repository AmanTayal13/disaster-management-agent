"""Deterministic evidence verification to block ungrounded/hallucinated fields."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Optional

_STOP_WORDS = {"of", "the", "and", "in", "for", "a", "an", "to", "at", "with", "type", "types"}

_REDUCTION_CUES = (
    "damage",
    "damaged",
    "lost",
    "loss",
    "spoil",
    "spoiled",
    "broken",
    "expire",
    "expired",
    "missing",
    "remove",
    "removed",
    "reduce",
    "reduced",
    "deduct",
    "deducted",
    "minus",
    "subtract",
    "shortage",
)

TX_TYPE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "restock": (
        "restock",
        "restocks",
        "restocked",
        "restocking",
        "re-stock",
        "re-stocked",
        "re-stocking",
        "add",
        "added",
        "adding",
        "add stock",
        "received",
        "receive",
        "replenish",
        "replenished",
        "refill",
        "refilled",
        "refilling",
        "top up",
        "topped up",
        "stock up",
        "stocked up",
        "fill up",
        "filled up",
        "supply",
        "supplied",
        "load",
        "loaded",
        "deposit",
        "increase",
        "more stock",
        "new stock",
    ),
    "damage": ("damage", "damaged", "spoiled", "broken", "expired", "lost", "ruined"),
    "adjustment": ("adjust", "adjusted", "adjustment", "correct", "correction", "recount"),
}


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    normalized: set[str] = set()
    for tok in tokens:
        if tok in _STOP_WORDS:
            continue
        normalized.add(tok)
        if len(tok) > 3 and tok.endswith("s"):
            normalized.add(tok[:-1])
    return normalized


def excerpt_in_message(evidence: Optional[str], user_message: str) -> bool:
    """Return True iff evidence is a non-empty verbatim substring of user_message."""
    if not evidence or not isinstance(evidence, str):
        return False
    ev = _collapse_ws(evidence).casefold()
    msg = _collapse_ws(user_message).casefold()
    return bool(ev) and ev in msg


def verify_text_evidence(
    value: Optional[str],
    evidence: Optional[str],
    user_message: str,
) -> bool:
    """Verify a string value appears inside a verbatim excerpt of user_message."""
    if not value or not isinstance(value, str):
        return False
    if not excerpt_in_message(evidence, user_message):
        return False
    val = _collapse_ws(value).casefold()
    ev = _collapse_ws(evidence or "").casefold()
    return bool(val) and val in ev


def verify_code_token_evidence(
    value: Optional[str],
    evidence: Optional[str],
    user_message: str,
) -> bool:
    """Verify a user-supplied code appears as a distinct token in evidence."""
    if not value or not isinstance(value, str):
        return False
    if not excerpt_in_message(evidence, user_message):
        return False
    code = value.strip().upper()
    ev_upper = (evidence or "").upper()
    return bool(re.search(rf"(?<![A-Z0-9]){re.escape(code)}(?![A-Z0-9])", ev_upper))


def verify_int_evidence(
    value: Optional[int],
    evidence: Optional[str],
    user_message: str,
    allow_signed_magnitude: bool = False,
) -> bool:
    """Verify an integer value matches an exact numeric token in evidence.

    Strips commas so '1,200' matches 1200, while preventing '100' from matching '1000'.
    When allow_signed_magnitude=True, permits negative integers whose absolute
    value appears in evidence only if user_message contains an explicit reduction cue.
    """
    if value is None or isinstance(value, bool) or not isinstance(value, int):
        return False
    if not excerpt_in_message(evidence, user_message):
        return False

    cleaned = (evidence or "").replace(",", "")
    signed_tokens = re.findall(r"(?<![A-Za-z0-9])-?\d+(?![A-Za-z0-9])", cleaned)
    if str(value) in signed_tokens:
        return True

    if allow_signed_magnitude and value < 0:
        unsigned_tokens = [tok.lstrip("-") for tok in signed_tokens]
        msg_lower = user_message.casefold()
        has_cue = "-" in (evidence or "") or any(
            re.search(rf"\b{re.escape(cue)}\b", msg_lower) for cue in _REDUCTION_CUES
        )
        if has_cue and str(abs(value)) in unsigned_tokens:
            return True

    return False


def verify_enum_evidence(
    value: Optional[str],
    evidence: Optional[str],
    user_message: str,
    allowed_values: Iterable[str],
    synonyms: Optional[Mapping[str, Iterable[str]]] = None,
) -> bool:
    """Verify an enum value is valid and explicitly stated in evidence.

    Pass synonyms=None (e.g. for priority) to strictly require the exact enum keyword.
    """
    if not value or not isinstance(value, str):
        return False
    allowed = {v.casefold() for v in allowed_values}
    val = value.strip().casefold()
    if val not in allowed:
        return False
    if not excerpt_in_message(evidence, user_message):
        return False

    ev_lower = (evidence or "").casefold()
    if re.search(rf"\b{re.escape(val)}\b", ev_lower):
        return True

    if synonyms and val in synonyms:
        for syn in synonyms[val]:
            if re.search(rf"\b{re.escape(syn.casefold())}\b", ev_lower):
                return True
    return False


def verify_catalog_entity_evidence(
    code: Optional[str],
    evidence: Optional[str],
    user_message: str,
    catalog_rows: list[dict[str, Any]],
    code_key: str,
    name_keys: tuple[str, ...],
) -> bool:
    """Verify a code exists in live catalog AND matches what evidence actually names."""
    if not code or not isinstance(code, str):
        return False
    if not excerpt_in_message(evidence, user_message):
        return False

    target_code = code.strip().upper()
    row = next(
        (r for r in catalog_rows if str(r.get(code_key, "")).strip().upper() == target_code),
        None,
    )
    if row is None:
        return False

    # Direct code match (e.g. "WH01", "WATER", "RQ1A2B")
    if verify_code_token_evidence(target_code, evidence, user_message):
        return True

    # Name / location match (e.g. "drinking water" or "water" -> WATER)
    ev_tokens = _tokenize(evidence or "")
    if not ev_tokens:
        return False

    for key in name_keys:
        raw_name = row.get(key)
        if not raw_name or not isinstance(raw_name, str):
            continue
        name_tokens = _tokenize(raw_name)
        if name_tokens and (ev_tokens & name_tokens):
            return True

    return False
