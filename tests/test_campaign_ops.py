"""Campaign operations: the plan, the memory guard, and resume.

These are the parts a long run depends on before it touches a GPU: what will be
loaded, whether it fits, and what happens after a preemption.  A bug here is
paid for in hours, not in a wrong decimal.

Mutation verdicts
-----------------
* ``test_plan_lists_only_the_baselines_by_default`` fails if the default grows
  to "every registry entry" and starts pulling gated 8B checkpoints.
* ``test_the_memory_guard_refuses_an_impossible_cpu_load`` fails if the guard
  silently accepts 8000M float32 on a laptop.
* ``test_resume_keeps_successful_rows`` fails if the second run drops the first
  model's row or re-runs it.
* ``test_resume_refuses_a_different_campaign_block`` fails if ``--resume``
  splices rows measured under a different seed or grid into one artifact, which
  leaves a single top-level campaign block describing two experiments.
"""

from __future__ import annotations

import json

import pytest
from rope_attribution import law_campaign as LC


def _registry():
    return LC.load_registry("configs/models.json")


def test_plan_lists_only_the_baselines_by_default() -> None:
    plan = LC.plan_campaign(_registry())
    assert [row["id"] for row in plan] == [
        "EleutherAI/pythia-160m",
        "JackFram/llama-160m",
        "HuggingFaceTB/SmolLM-135M",
        "EleutherAI/pythia-410m-deduped",
    ]
    for row in plan:
        assert row["status"] == "baseline"
        assert row["checkpoint"] is None
        assert row["estimated_bytes"] > 0


def test_plan_can_show_a_blocked_entry_and_its_missing_checkpoint() -> None:
    plan = LC.plan_campaign(_registry(), model_ids=["local:train_303m"])
    row = plan[0]
    assert row["status"] == "blocked-checkpoint"
    assert row["adapter"] == "own"
    assert row["checkpoint"] == "checkpoints/train_303m.pt"
    assert row["checkpoint_exists"] is False


def test_plan_does_not_load_a_model(monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("plan must not load a checkpoint")

    monkeypatch.setattr(LC.RM, "load_model", refuse)
    assert LC.plan_campaign(_registry())


def test_the_memory_estimate_scales_with_dtype() -> None:
    entry = {"id": "x", "params_m": 1000}
    assert LC.estimate_memory_bytes(entry, "float32") == int(1000e6 * 4 * 1.25)
    assert LC.estimate_memory_bytes(entry, "bfloat16") == int(1000e6 * 2 * 1.25)
    with pytest.raises(ValueError, match="dtype"):
        LC.estimate_memory_bytes(entry, "int8")


def test_the_memory_guard_refuses_an_impossible_cpu_load(monkeypatch) -> None:
    monkeypatch.setattr(LC, "available_memory_bytes", lambda: 4 * 2**30)
    entry = {"id": "huge/model", "params_m": 8000}
    with pytest.raises(RuntimeError, match="needs about"):
        LC.memory_guard(entry, "float32", "cpu")


def test_the_memory_guard_accepts_a_small_cpu_load(monkeypatch) -> None:
    monkeypatch.setattr(LC, "available_memory_bytes", lambda: 8 * 2**30)
    report = LC.memory_guard({"id": "tiny", "params_m": 1}, "float32", "cpu")
    assert report["checked"] is True
    assert report["headroom"] > 0


def test_the_memory_guard_does_not_check_a_non_cpu_device() -> None:
    report = LC.memory_guard({"id": "big", "params_m": 8000}, "bfloat16", "xla")
    assert report["checked"] is False
    assert "xla" in report["reason"]


def test_resume_keeps_successful_rows(monkeypatch) -> None:
    calls: list[str] = []

    def fake_run(entry, **_kwargs):
        calls.append(entry["id"])
        return {"status": "ok", "provenance": {"model_id": entry["id"]}}

    monkeypatch.setattr(LC, "run_model", fake_run)
    registry = {
        "schema": LC.REGISTRY_SCHEMA,
        "campaign": {"seed": 7, "windows": [2], "distance_grid": [1]},
        "models": [
            {
                "id": "a/model",
                "revision": "a" * 40,
                "role": "x",
                "family": "llama",
                "params_m": 1,
                "gated": False,
                "adapter": "flat",
                "hardware": "cpu",
                "status": "baseline",
                "expected": {"hidden_size": 32},
            },
            {
                "id": "b/model",
                "revision": "b" * 40,
                "role": "x",
                "family": "llama",
                "params_m": 1,
                "gated": False,
                "adapter": "flat",
                "hardware": "cpu",
                "status": "baseline",
                "expected": {"hidden_size": 32},
            },
        ],
    }
    first = LC.run_campaign(registry)
    assert calls == ["a/model", "b/model"]
    second = LC.run_campaign(registry, existing=first)
    assert calls == ["a/model", "b/model"]
    assert second["n_models"] == 2
    assert second["n_errors"] == 0


def test_resume_runs_a_model_that_failed(monkeypatch) -> None:
    calls: list[str] = []

    def failing(entry, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(LC, "run_model", failing)
    registry = {
        "schema": LC.REGISTRY_SCHEMA,
        "campaign": {"seed": 7, "windows": [2], "distance_grid": [1]},
        "models": [
            {
                "id": "a/model",
                "revision": "a" * 40,
                "role": "x",
                "family": "llama",
                "params_m": 1,
                "gated": False,
                "adapter": "flat",
                "hardware": "cpu",
                "status": "baseline",
                "expected": {"hidden_size": 32},
            }
        ],
    }
    first = LC.run_campaign(registry)
    assert first["n_errors"] == 1

    def passing(entry, **_kwargs):
        calls.append(entry["id"])
        return {"status": "ok", "provenance": {"model_id": entry["id"]}}

    monkeypatch.setattr(LC, "run_model", passing)
    payload = LC.run_campaign(registry, existing=first)
    assert calls == ["a/model"]
    assert payload["n_errors"] == 0


def test_resume_refuses_a_different_campaign_block(monkeypatch) -> None:
    def fake_run(entry, **_kwargs):
        return {"status": "ok", "provenance": {"model_id": entry["id"]}}

    monkeypatch.setattr(LC, "run_model", fake_run)
    registry = {
        "schema": LC.REGISTRY_SCHEMA,
        "campaign": {"seed": 7, "windows": [2], "distance_grid": [1]},
        "models": [
            {
                "id": "a/model",
                "revision": "a" * 40,
                "role": "x",
                "family": "llama",
                "params_m": 1,
                "gated": False,
                "adapter": "flat",
                "hardware": "cpu",
                "status": "baseline",
                "expected": {"hidden_size": 32},
            }
        ],
    }
    first = LC.run_campaign(registry)
    with pytest.raises(ValueError, match="resume refused"):
        LC.run_campaign(registry, seed=8, existing=first)


def test_main_plan_prints_json_without_loading(capsys, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise AssertionError("plan must not load a checkpoint")

    monkeypatch.setattr(LC.RM, "load_model", refuse)
    assert LC.main(["--plan", "--models", "EleutherAI/pythia-160m"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["id"] == "EleutherAI/pythia-160m"
