"""The prompt manifest is the text half of the campaign's provenance.

The registry pins weights; this file pins the strings those weights read.  A
silent edit to one prompt changes every rate in the paper, so the manifest and
``real_model.DEFAULT_PROMPTS`` must agree byte for byte.

Mutation verdict: changing a prompt in either place without regenerating the
manifest fails the hash comparison; adding a prompt without updating the count
fails the length check.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rope_attribution import real_model as RM

MANIFEST = Path(__file__).resolve().parent.parent / "configs" / "prompts.json"
SCHEMA = "rope_attribution/prompt_manifest/v1"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_manifest_schema_and_seed() -> None:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert data["schema"] == SCHEMA
    assert data["seed"] == RM.DEFAULT_SEED


def test_the_short_prompts_match_the_module() -> None:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert [row["text"] for row in data["prompts"]] == list(RM.DEFAULT_PROMPTS)
    assert [row["index"] for row in data["prompts"]] == list(range(len(RM.DEFAULT_PROMPTS)))
    for row in data["prompts"]:
        assert row["sha256"] == _digest(row["text"])


def test_the_long_texts_match_the_module() -> None:
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert [row["text"] for row in data["long_texts"]] == list(RM.DEFAULT_LONG_TEXTS)
    for row in data["long_texts"]:
        assert row["sha256"] == _digest(row["text"])
