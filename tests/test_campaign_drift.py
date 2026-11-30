"""The drift gate: a fresh campaign must reproduce the committed one.

CI cannot re-run the three baselines on every push, but when it does redownload
them it needs a decision rule sharper than "diff the JSON".  The artifact
records the hostname, the commit and the platform, so byte identity is not
available; the measurement is.  These tests pin that rule.

Mutation verdicts
-----------------
* ``test_identical_artifacts_have_no_drift`` fails if the comparison invents a
  difference on its own output.
* ``test_a_headline_beyond_tolerance_is_reported`` fails if the tolerance is so
  loose that a table-changing move passes; the perturbation here (28% -> 30%)
  is the size of the paper's per-model spread.
* ``test_a_headline_inside_tolerance_is_ignored`` fails if the tolerance is so
  tight that float32 BLAS noise between two Linux hosts fails the job.
* ``test_a_missing_model_is_reported`` and ``test_a_changed_campaign_field_is_reported``
  fail if the gate only compares the numbers it recognises and silently accepts
  a different model set or grid.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from scripts import check_campaign_drift as CD

ROOT = Path(__file__).resolve().parent.parent
COMMITTED = ROOT / "results" / "law_campaign.json"


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(COMMITTED.read_text(encoding="utf-8"))


def test_identical_artifacts_have_no_drift(committed) -> None:
    assert CD.compare(committed, json.loads(json.dumps(committed))) == []


def test_the_committed_artifact_has_the_schema_the_gate_expects(committed) -> None:
    assert committed["schema"] == CD.SCHEMA


def test_a_headline_beyond_tolerance_is_reported(committed) -> None:
    fresh = json.loads(json.dumps(committed))
    row = fresh["models"][0]
    before = row["headline"]["sign_flip_fraction_pooled"]
    row["headline"]["sign_flip_fraction_pooled"] = before + 0.02
    failures = CD.compare(committed, fresh)
    assert [f["field"] for f in failures] == ["headline.sign_flip_fraction_pooled"]
    assert failures[0]["expected"] == before


def test_a_headline_inside_tolerance_is_ignored(committed) -> None:
    fresh = json.loads(json.dumps(committed))
    row = fresh["models"][0]
    before = row["headline"]["sign_flip_fraction_pooled"]
    fresh_value = before * (1.0 + 1e-6)
    row["headline"]["sign_flip_fraction_pooled"] = fresh_value
    assert CD.compare(committed, fresh) == []
    assert not math.isclose(before, before + 0.02, rel_tol=CD.RTOL, abs_tol=CD.ATOL)


def test_a_missing_model_is_reported(committed) -> None:
    fresh = json.loads(json.dumps(committed))
    dropped = fresh["models"].pop()["provenance"]["model_id"]
    failures = CD.compare(committed, fresh)
    assert failures == [
        {
            "scope": "models",
            "field": "model_ids",
            "expected": sorted(
                row["provenance"]["model_id"] for row in committed["models"]
            ),
            "actual": sorted(
                row["provenance"]["model_id"] for row in fresh["models"]
            ),
        }
    ]
    assert dropped not in [row["provenance"]["model_id"] for row in fresh["models"]]


def test_a_changed_campaign_field_is_reported(committed) -> None:
    fresh = json.loads(json.dumps(committed))
    fresh["campaign"]["n_pairs"] = 32
    failures = CD.compare(committed, fresh)
    assert failures == [
        {
            "scope": "campaign",
            "field": "n_pairs",
            "expected": committed["campaign"]["n_pairs"],
            "actual": 32,
        }
    ]


def test_a_changed_head_count_is_reported(committed) -> None:
    fresh = json.loads(json.dumps(committed))
    fresh["models"][0]["collapse"]["n_heads"] += 1
    failures = CD.compare(committed, fresh)
    assert failures[0]["field"] == "collapse.n_heads"


def test_an_error_row_is_reported(committed) -> None:
    fresh = json.loads(json.dumps(committed))
    fresh["models"][0]["status"] = "error"
    failures = CD.compare(committed, fresh)
    assert failures == [
        {
            "scope": fresh["models"][0]["provenance"]["model_id"],
            "field": "status",
            "expected": "ok",
            "actual": "error",
        }
    ]


def test_a_foreign_schema_is_refused(committed) -> None:
    with pytest.raises(ValueError, match="schema"):
        CD.compare({"schema": "other"}, committed)
    with pytest.raises(ValueError, match="schema"):
        CD.compare(committed, {"schema": "other"})


def test_the_cli_returns_zero_for_identical_files(tmp_path, capsys) -> None:
    assert CD.main([str(COMMITTED), str(COMMITTED)]) == 0
    assert capsys.readouterr().out.strip() == "DRIFT: none"


def test_the_cli_returns_one_and_names_the_field(tmp_path, capsys) -> None:
    data = json.loads(COMMITTED.read_text(encoding="utf-8"))
    data["models"][0]["headline"]["sign_flip_fraction_pooled"] = 0.99
    fresh = tmp_path / "fresh.json"
    fresh.write_text(json.dumps(data), encoding="utf-8")
    assert CD.main([str(COMMITTED), str(fresh)]) == 1
    captured = capsys.readouterr()
    assert "headline.sign_flip_fraction_pooled" in captured.out
    assert "DRIFT: 1 field(s) differ" in captured.err
