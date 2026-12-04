"""Tests for the stage planner and the fit gate in ``pipeline.py``.

Mutation verdicts.  Each test below is the detector for one source mutation,
and it is the right detector because it asserts the exact contract that
mutation breaks:

* ``test_plan_ranges_cover_every_layer_once``: dropping the last layer or
  overlapping two ranges leaves a gap or a duplicate in ``covered``, so the
  ordered comparison with ``range(7)`` fails.  Coverage is the planner's
  primary contract: every layer belongs to exactly one stage.
* ``test_plan_balances_a_heavy_embedding``: replacing the DP with
  ``n_layers // n_stages`` gives ``((0, 4), (4, 8))``, whose peaks are 140
  and 40, not the expected ``((0, 1), (1, 8))``.  A planner that ignores the
  embedding leaves the first stage overweight.
* ``test_plan_refuses_more_stages_than_layers``: removing the stage-count
  guard lets ``n_stages=3`` through for two layers, so no ``ValueError`` is
  raised and ``pytest.raises`` fails.
* ``test_plan_refuses_a_stage_over_hbm``: dropping the reserve from
  ``peak_bytes`` or the ``peak > hbm`` comparison leaves ``fits`` true and
  ``enforce_fit`` silent, so both assertions fail.  The gate exists to turn
  an over-budget plan into an error before any weights are downloaded.
* ``test_plan_tie_break_gives_stage_zero_fewer_layers``: choosing the largest
  first-stage ``j`` that preserves the optimum yields ``(0, 3)`` for seven
  equal layers in three stages, not ``(0, 1)``.  The smallest-``j`` rule is
  what moves layers off a stage that also carries a heavy embedding.
* ``test_plan_refuses_an_unsupported_rope_type_before_download``: removing the
  rope-type guard lets ``llama3`` and ``yarn`` through, so ``pytest.raises``
  fails.  The guard exists to refuse a non-pure rotation before any weights are
  downloaded, not to discover it after the forward.
* ``test_plan_excludes_the_lm_head``: including ``lm_head`` or the final norm
  in the per-layer sum makes ``sum(plan.stage_bytes)`` exceed
  ``total - excluded``.  Both tensors are deleted before the forward, so
  charging them would overstate the stage that will actually run.
* ``test_expected_geometry_reads_the_model_geometry``: hard-coding
  ``n_heads=1`` or omitting ``freqs_by_layer`` breaks the assertions on the
  geometry and the per-layer ladder.  The plan is only comparable to the
  stage's manifest if it is read from the model, not guessed.
* ``test_expected_geometry_keeps_flat_layer_types``: reverting the flat branch
  to ``layer_types = None`` fails this test because it compares the exact field
  ``run_stage`` will compare via ``run_key``.  A flat model with a non-empty
  ``layer_types`` (Gemma 2, Qwen3, SmolLM3) would otherwise produce a different
  expected block and a different run key than the live manifest.
* ``test_plan_payload_round_trips_and_rejects_tampering``: omitting
  ``capture_layers`` fails the explicit assertion, and hashing the payload
  including ``plan_sha256`` makes ``read_plan`` unable to reproduce the digest,
  so the tamper is either undetected or every honest plan is refused.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from rope_attribution import pipeline as P
from rope_attribution import real_model as RM
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)


def test_plan_ranges_cover_every_layer_once():
    plan = P.plan_stages([10] * 7, 0, n_stages=3,
                         activation_bytes=0, reserve_bytes=0, hbm_bytes=1000)
    covered = [i for lo, hi in plan.ranges for i in range(lo, hi)]
    assert covered == list(range(7))
    assert all(hi > lo for lo, hi in plan.ranges)


def test_plan_balances_a_heavy_embedding():
    plan = P.plan_stages([10] * 8, 100, n_stages=2,
                         activation_bytes=0, reserve_bytes=0, hbm_bytes=1000)
    assert plan.ranges == ((0, 1), (1, 8))


def test_plan_refuses_more_stages_than_layers():
    with pytest.raises(ValueError, match="more stages"):
        P.plan_stages([10] * 2, 0, n_stages=3,
                      activation_bytes=0, reserve_bytes=0, hbm_bytes=1000)


def test_plan_refuses_a_stage_over_hbm():
    plan = P.plan_stages([10] * 4, 0, n_stages=2,
                         activation_bytes=5, reserve_bytes=5, hbm_bytes=19)
    assert plan.fits is False
    with pytest.raises(MemoryError, match="stage 0.*30.*19"):
        P.enforce_fit(plan)


def test_plan_tie_break_gives_stage_zero_fewer_layers():
    plan = P.plan_stages([10] * 7, 0, n_stages=3,
                         activation_bytes=0, reserve_bytes=0, hbm_bytes=1000)
    assert plan.ranges[0] == (0, 1)


def _llama_config():
    return LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
    )


class FixedTokenizer:
    def __init__(self, n):
        self.n = n

    def __call__(self, text, return_tensors="pt"):
        return {"input_ids": torch.arange(1, self.n + 1).unsqueeze(0)}


def _tiny_llama():
    model = LlamaForCausalLM(_llama_config()).eval()
    return RM.Loaded("tiny/llama", model, FixedTokenizer(5))


def test_plan_refuses_an_unsupported_rope_type_before_download():
    P.check_rope_type(SimpleNamespace(rope_parameters={"rope_type": "default"}))
    P.check_rope_type(SimpleNamespace(rope_parameters={
        "sliding_attention": {"rope_type": "default"},
        "full_attention": {"rope_type": "linear", "factor": 8.0},
    }))
    with pytest.raises(ValueError, match="llama3"):
        P.check_rope_type(SimpleNamespace(
            rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0}))
    with pytest.raises(ValueError, match="yarn"):
        P.check_rope_type(SimpleNamespace(
            rope_parameters={"sliding_attention": {"rope_type": "yarn"}}))


def test_plan_excludes_the_lm_head():
    model = _tiny_llama().model
    plan = P.plan_from_model(model, model.config, dtype_bytes=4, n_stages=2,
                             max_tokens=5, reserve_bytes=0, hbm_bytes=10**9)
    total = sum(p.numel() for p in model.parameters()) * 4
    excluded = sum(p.numel() for n, p in model.named_parameters()
                   if n == "lm_head.weight" or n == "model.norm.weight") * 4
    assert sum(plan.stage_bytes) == total - excluded


def test_expected_geometry_reads_the_model_geometry():
    loaded = _tiny_llama()
    got = P.expected_geometry(
        loaded.model, loaded.model.config, model_id="tiny/llama",
        revision=None, prompt_sha256=["a"], max_tokens=5, adapter="flat")
    assert got["n_layers"] == 2 and got["n_heads"] == 4
    assert got["head_dim"] == 8 and got["qk_norm"] is False
    assert len(got["freqs_by_layer"]) == 2
    assert got["prompt_sha256"] == ["a"]


def test_expected_geometry_keeps_flat_layer_types():
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
    )
    model = Qwen3ForCausalLM(config).eval()
    got = P.expected_geometry(
        model, config, model_id="tiny/qwen3", revision=None,
        prompt_sha256=["a"], max_tokens=5, adapter="flat")
    assert got["layer_types"] == list(config.layer_types)
    assert got["layer_types"] is not None


def test_plan_payload_round_trips_and_rejects_tampering(tmp_path):
    plan = P.plan_stages([10, 10], 0, n_stages=2, activation_bytes=0,
                         reserve_bytes=0, hbm_bytes=1000)
    expected = {"model_id": "tiny/llama", "n_layers": 2}
    payload = P.plan_payload(plan, model_id="tiny/llama",
                             revision="abc", dtype="float32", max_tokens=5,
                             capture_layers=[0, 1], n_prompts=1,
                             prompt_digest="d", n_heads=4, head_dim=8,
                             xla_version="absent", expected=expected,
                             run_key="r")
    assert payload["capture_layers"] == [0, 1]
    assert payload["expected"] == expected and payload["run_key"] == "r"
    written = P.write_plan(tmp_path / "plan.json", payload)
    assert P.read_plan(tmp_path / "plan.json") == written
    written["ranges"] = [[0, 99]]
    (tmp_path / "plan.json").write_text(json.dumps(written))
    with pytest.raises(ValueError, match="plan_sha256"):
        P.read_plan(tmp_path / "plan.json")
