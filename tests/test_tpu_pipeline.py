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
* ``test_meta_model_keeps_every_parameter_on_meta``: building the wrapper
  outside ``with torch.device("meta")`` materialises every parameter on CPU, so
  the device assertions fail.  Allocating nothing before the local tensors are
  chosen is the builder's whole point.
* ``test_stage_keeps_only_local_decoder_layers``: leaving a non-local layer in
  place keeps its parameters, so the ``SkipLayer`` and ``real_layers``
  assertions fail; the stage would also hold weights another worker owns.
* ``test_stage_preserves_gemma_global_mask_index``: slicing ``base.layers``
  renumbers the positions the mask is chosen by (Gemma selects
  ``config.layer_types[i]`` from ``enumerate(self.layers)``), so layer 1 gets
  the sliding-attention mask instead of the full one and the 12-token
  comparison is off by order 1.
* ``test_stage_moves_every_tensor_to_the_device``: removing the single
  ``_move_to`` call leaves ``moves`` empty and the stage on its loading device,
  so both the call count and the device assertions fail.
* ``test_stage_refuses_a_missing_weight``: making ``resolve_weight`` return
  ``None`` or skip a name it cannot resolve removes the named refusal, so the
  builder never raises the ``RuntimeError`` that mentions ``q_proj.weight`` and
  ``pytest.raises(match=...)`` fails.  The ``strict=False`` load is not by
  itself the detector: ``resolve_weight`` raises first, so relaxing only the
  post-load missing-key check leaves this test green.  The refusal exists to
  turn a missing shard into a named error, not a silent zero.
* ``test_stage_refuses_more_bytes_than_planned``: dropping the ``planned_bytes``
  comparison lets a stage larger than its budget build, so no ``RuntimeError``
  matches ``planned``.  The plan is only binding if the build re-checks it.
* ``test_stage_requests_no_remote_weight``: loading the full state dict (or the
  LM head) makes the spy see ``layers.0`` or ``lm_head`` names, which are
  exactly the downloads the sharding plan exists to avoid.
* ``test_stage_refuses_a_failed_config_validation``: accepting
  ``config_matches_checkpoint is not True`` removes the refusal, so
  ``pytest.raises`` fails; the message must say ``rotary ladder`` so the
  operator sees which check refused the stage.
* ``test_gemma3_multimodal_config_is_unwrapped``: dropping the ``_text_config``
  unwrap from ``check_rope_type``, ``plan_from_model`` or ``expected_geometry``
  reads the multimodal wrapper instead of the text tower: the first raises
  ``config has no rope_parameters``, the second ``config has none of
  hidden_size, n_embd``, and the third ``AttributeError:
  'Gemma3Config' object has no attribute 'max_position_embeddings'``, so the
  text and multimodal calls stop comparing equal.  One checkpoint must gate,
  plan and measure identically through either config shape.
* ``test_stage_builds_gemma3_from_text_and_multimodal_configs``: dropping the
  unwrap from ``build_stage`` passes the multimodal wrapper to
  ``type(old_rotary)(config)``, so the rotary rebuild raises ``AttributeError:
  'Gemma3Config' object has no attribute 'max_position_embeddings'`` before a
  weight is loaded; storing the wrapper on ``Stage.config`` would also make the
  stage's recorded geometry differ from the config it was built from.
* ``test_head_arrays_expand_grouped_query_attention``: dropping the
  grouped-query expansion leaves two key heads instead of four, so the shape
  assertion fails before the head-order assertions are reached.  Expanding with
  a plain ``repeat`` keeps the shape but produces ``[k0, k1, k0, k1]``, which
  fails the ``k_np[0] == k_np[1]`` assertion; the existing extractor equality
  test is the end-to-end detector for both.
* ``test_prompts_are_tokenized_once_by_the_parent``: tokenising inside a per
  prompt loop twice, or calling ``prompt_payload`` again, makes the counter see
  four calls instead of two.  The parent must freeze the ids once so every
  stage consumes the same token stream.
* ``test_read_prompts_refuses_a_hand_edited_token_id``: removing the digest
  recompute in ``read_prompts`` lets an edited token id through, so no
  ``ValueError`` matches ``digest``.  The digest is the only barrier between a
  hand-edited file and the token ids behind the run key.
* ``test_verify_boundary_is_false_for_a_malformed_sidecar``: removing the
  ``isinstance(sidecar, dict)`` guard makes a valid-JSON list raise
  ``AttributeError`` from ``.get``; reverting the widened ``except`` to
  ``(OSError, ValueError)`` makes a null ``n_tokens`` raise ``TypeError`` from
  ``int(None)``.  Neither is allowed to escape the resume check.
* ``test_boundary_round_trip_is_exact``: storing the boundary as float16 or
  truncating it makes ``array_equal`` fail; float32 is lossless for both a
  float32 and a bfloat16 source, which is what the transport promises.
* ``test_boundary_tamper_is_refused``: trusting the path without the sidecar
  hash lets the appended bytes through, so ``pytest.raises`` fails.  The
  sidecar is the only thing binding the file's bytes to the run.
* ``test_boundary_must_match_the_prompt_length``: accepting any ``n_tokens``
  lets a stale or foreign boundary pass, so no ``RuntimeError`` matches
  ``n_tokens``.  A boundary from another prompt set must not be consumed.
* ``test_boundary_timeout_names_the_producer``: omitting the producer rank,
  prompt, or layer directory from the ``TimeoutError`` message makes the regex
  fail; the message is the only trace of which worker stalled.
* ``test_boundary_sees_an_error_marker_written_while_polling``: checking the
  marker only before the wait lets a producer that dies mid-poll run the
  consumer to its timeout, so the expected ``RuntimeError`` is a
  ``TimeoutError`` instead.
* ``test_expected_manifest_counts_global_layers``: using ``len(attns)`` instead
  of ``config.num_hidden_layers`` makes a one-layer stage advertise one layer,
  so the manifest's ``n_layers`` and ladder row count no longer describe the
  whole model the run key is computed against.
* ``test_expected_manifest_reads_the_live_flat_ladder``: rebuilding the ladder
  from ``inv_freq(rope_dim, theta)`` (monkeypatched to zeros) instead of reading
  the live ``inv_freq`` buffer makes the first row zeros; the stored manifest
  must divide by the ladder the checkpoint actually rotated with.
* ``test_expected_manifest_refuses_a_ladder_mismatch``: accepting
  ``config_matches_checkpoint is False`` removes the refusal that keeps a
  checkpoint whose declared ladder disagrees with its buffer out of a run.
* ``test_resume_skips_a_finished_prompt``: dropping the boundary/chunk reuse
  check calls the poisoned forward on a prompt whose outputs are already on
  disk; a resumed stage must not redo finished work.
* ``test_resume_does_not_rewrite_done_chunks``: always calling ``write_chunk``
  (dropping both the prompt-level skip and the per-chunk reuse check) records a
  call for a finished chunk; rewriting a valid chunk changes its bytes and
  invalidates any manifest already merged from it.
* ``test_resume_rewrites_only_the_missing_chunk``: rewriting every chunk on a
  partial recompute records two calls instead of one; a hash-valid chunk must
  survive a recompute triggered by its neighbour.
* ``test_stage_refuses_a_plan_mismatch``: ignoring ``plan["run_key"]`` accepts
  a stale key and no ``RuntimeError`` is raised; the run key binds the geometry,
  prompt digest and dtype to the plan the worker was handed.
* ``test_merge_refuses_conflicting_hashes``: last-writer-wins on a hash conflict
  drops the named refusal, so ``pytest.raises(match="conflicting")`` fails. Two
  different hashes for one ``(prompt, layer)`` are tampering, not a duplicate.
* ``test_merge_drops_a_missing_chunk``: keeping a row whose file is gone leaves
  two chunks and reports ``complete=True``; the hash check is what makes an
  incomplete merge observable so a rerun can replace the missing chunk.
* ``test_merge_is_incomplete_without_a_rank``: marking completion from a full
  capture list instead of the actual chunks makes ``complete=True`` despite the
  unrun stage; ``missing_ranks`` is the operator's trace of a dead worker.
* ``test_merge_ignores_a_stale_rank``: merging every rank regardless of
  ``run_key`` keeps the tampered rank's chunks and reports ``complete=True``; the
  run key is the only filter that keeps a stale prompt/ladder out of a new run.
* ``test_merge_refuses_an_expected_mismatch``: bypassing the ``expected`` check
  would merge two geometries under one run key and ``pytest.raises`` fails.
  ``test_merge_tolerates_a_non_dict_prior_manifest``: without the non-dict guard
  in ``read_manifest``, a valid-JSON list raises ``AttributeError`` from
  ``.get`` instead of falling back to a fresh ``created_utc``.
* ``test_pipeline_matches_full_llama`` / ``gemma2`` / ``gemma3`` / ``pythia`` /
  ``qwen3``: a wrong global layer offset or a wrong layer list breaks the
  stage, and a zeroed position ladder changes the captured q/k by order 1, so
  the comparison with the full live model fails. Each family exercises a
  distinct adapter on the same merge-and-compare path. The Gemma fixtures use
  six layers split 3+3: a stage with several real layers is the deployment
  shape, and an odd offset is what makes a trimmed ``base.layers`` select the
  wrong mask (and, for Gemma 3, the wrong per-type ladder) for a layer that
  feeds a later capture. Slicing ``base.layers`` therefore fails both Gemma
  tests; a 2-layer/2-stage fixture hides it because the wrong mask lands on the
  final layer, whose mask never reaches a captured q/k. The live oracle shares
  ``RM._qkv_projector``/``split_fused_qkv``, so those two mutations are NOT
  detected here: they are caught by
  ``test_real_model.py::test_qk_normalised_checkpoint_captures_the_post_norm_vector``
  and ``::test_fused_qkv_is_split_per_head_not_in_contiguous_thirds``. The
  pipeline-side variants (skip the norm at the call site, contiguous fused
  split at the call site) remain this test's transport detectors.
* ``test_merged_manifest_loads_as_an_extracted_loaded``: the merge output must
  load through the campaign's extracted path. Dropping ``prompts`` or
  ``freqs_by_layer`` from the merged manifest makes ``read_manifest`` raise, and
  a wrong chunk row breaks the live comparison. The other
  ``extracted_loaded`` tests cover only extractor-written manifests.
* ``test_one_stage_pipeline_equals_the_extractor``: sending ``inputs_embeds`` on
  rank 0 or zeroing ``position_ids`` changes the captured heads, so the
  comparison with ``extract_from_loaded`` fails. One stage makes the two graphs
  directly comparable; merely dropping ``position_ids`` is not a detector,
  because the default is the same ``arange`` the pipeline passes.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rope_attribution import pipeline as P
from rope_attribution import real_model as RM
from rope_attribution import tpu_extract as TX
from transformers import (
    AutoModelForCausalLM,
    Gemma2Config,
    Gemma2ForCausalLM,
    Gemma3Config,
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    GPTNeoXConfig,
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


def _weights():
    return P.DictWeights(_tiny_llama().model.state_dict(), dtype=torch.float32)


def _gemma3_text_config():
    return Gemma3TextConfig(
        num_hidden_layers=2, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        vocab_size=64, max_position_embeddings=32,
        sliding_window=4, sliding_window_pattern=2,
        layer_types=["sliding_attention", "full_attention"],
    )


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


def test_meta_model_keeps_every_parameter_on_meta():
    model = P.meta_model(_llama_config(), torch.float32)
    assert all(p.device.type == "meta" for p in model.parameters())
    assert all(b.device.type == "meta" for b in model.buffers())


def test_stage_keeps_only_local_decoder_layers():
    model = _tiny_llama().model
    stage = P.build_stage(P.DictWeights(model.state_dict(),
                                        dtype=torch.float32),
                          model.config, 1, 2, device="cpu",
                          dtype=torch.float32)
    assert set(stage.real_layers) == {1}
    assert isinstance(stage.base.layers[0], P.SkipLayer)
    assert stage.base.layers[1] is stage.real_layers[1]
    assert stage.model.lm_head is None
    assert stage.base.embed_tokens is None
    assert isinstance(stage.base.norm, torch.nn.Identity)


def test_stage_preserves_gemma_global_mask_index():
    cfg = Gemma2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=32,
        sliding_window=4, sliding_window_pattern=2)
    full = Gemma2ForCausalLM(cfg).eval()
    ids = torch.arange(1, 13).unsqueeze(0)
    states = {}
    handles = [
        layer.register_forward_hook(
            lambda m, args, out, idx=idx: states.__setitem__(
                idx, out if torch.is_tensor(out) else out[0]))
        for idx, layer in enumerate(full.model.layers)
    ]
    try:
        full.model(input_ids=ids, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    stage = P.build_stage(
        P.DictWeights(full.state_dict(), dtype=torch.float32),
        cfg, 1, 2, device="cpu", dtype=torch.float32)
    got = stage.base(
        inputs_embeds=states[0],
        position_ids=torch.arange(12).unsqueeze(0),
        use_cache=False, return_dict=True).last_hidden_state
    assert torch.allclose(got, states[1], atol=1e-6, rtol=1e-5)


def test_stage_moves_every_tensor_to_the_device(monkeypatch):
    moves = []
    real = P._move_to
    monkeypatch.setattr(
        P, "_move_to",
        lambda model, device: (moves.append(device), real(model, device))[1])
    stage = P.build_stage(_weights(), _llama_config(), 0, 2,
                          device="cpu", dtype=torch.float32)
    assert moves == ["cpu"]
    assert all(p.device.type == "cpu" for p in stage.model.parameters())
    assert all(b.device.type == "cpu" for b in stage.model.buffers())


def test_stage_refuses_a_missing_weight():
    state = _tiny_llama().model.state_dict()
    del state["model.layers.1.self_attn.q_proj.weight"]
    with pytest.raises(RuntimeError, match="layers.1.self_attn.q_proj.weight"):
        P.build_stage(P.DictWeights(state, dtype=torch.float32),
                      _llama_config(), 0, 2, device="cpu", dtype=torch.float32)


def test_stage_refuses_more_bytes_than_planned():
    with pytest.raises(RuntimeError, match="planned"):
        P.build_stage(_weights(), _llama_config(), 0, 2,
                      device="cpu", dtype=torch.float32, planned_bytes=1)


def test_stage_requests_no_remote_weight():
    requested = []

    class Spy(P.DictWeights):
        def tensor(self, name):
            requested.append(name)
            return super().tensor(name)

    state = _tiny_llama().model.state_dict()
    P.build_stage(Spy(state, dtype=torch.float32), _llama_config(), 1, 2,
                  device="cpu", dtype=torch.float32)
    assert any("layers.1." in n for n in requested)
    assert not any("layers.0." in n or "layers.2." in n for n in requested)
    assert not any(n.startswith("lm_head") for n in requested)


def test_stage_refuses_a_failed_config_validation(monkeypatch):
    monkeypatch.setattr(RM, "validate_config",
                        lambda model: {"config_matches_checkpoint": False})
    with pytest.raises(RuntimeError, match="rotary ladder"):
        P.build_stage(_weights(), _llama_config(), 0, 2,
                      device="cpu", dtype=torch.float32)


def test_gemma3_multimodal_config_is_unwrapped():
    """Verdict: an unwrap removed at any read site breaks the equality.

    ``check_rope_type`` then raises "config has no rope_parameters",
    ``plan_from_model`` "config has none of hidden_size, n_embd", and
    ``expected_geometry`` ``AttributeError: max_position_embeddings``; those are
    the reads that must happen on the text tower.
    """
    text = _gemma3_text_config()
    multi = Gemma3Config(text_config=_gemma3_text_config())

    meta = P.meta_model(multi, torch.float32)
    assert all(p.device.type == "meta" for p in meta.parameters())
    assert all(b.device.type == "meta" for b in meta.buffers())
    assert P.base_model(meta).config.num_hidden_layers == 2

    P.check_rope_type(multi)
    with pytest.raises(ValueError, match="llama3"):
        P.check_rope_type(SimpleNamespace(
            rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0}))

    kwargs = dict(dtype_bytes=2, n_stages=1, max_tokens=8, reserve_bytes=0,
                  hbm_bytes=10**9)
    got = P.plan_from_model(P.meta_model(multi, torch.float32), multi,
                            **kwargs)
    want = P.plan_from_model(P.meta_model(text, torch.float32), text, **kwargs)
    assert got == want

    model = Gemma3ForCausalLM(text).eval()
    geometry = dict(model_id="tiny/gemma3", revision=None,
                    prompt_sha256=["p"], max_tokens=8, adapter="gemma3")
    assert P.expected_geometry(model, multi, **geometry) == P.expected_geometry(
        model, text, **geometry)
    assert P.expected_geometry(model, multi, **geometry)["n_layers"] == 2


def test_stage_builds_gemma3_from_text_and_multimodal_configs():
    """Verdict: without the unwrap, ``build_stage`` fails at the rotary rebuild.

    ``type(old_rotary)(Gemma3Config(...))`` raises ``AttributeError:
    max_position_embeddings``, and ``Stage.config`` would hold the wrapper
    rather than the text config the stage was built from.
    """
    text = _gemma3_text_config()
    multi = Gemma3Config(text_config=_gemma3_text_config())
    model = Gemma3ForCausalLM(text).eval()
    weights = P.DictWeights(model.state_dict(), dtype=torch.float32)

    stage_text = P.build_stage(weights, text, 0, 2, device="cpu",
                               dtype=torch.float32)
    stage_multi = P.build_stage(weights, multi, 0, 2, device="cpu",
                                dtype=torch.float32)

    assert stage_multi.config is multi.text_config
    assert set(stage_multi.real_layers) == {0, 1}
    geometry = dict(model_id="tiny/gemma3", revision=None,
                    prompt_sha256=["p"], max_tokens=8, adapter="gemma3")
    assert P.expected_geometry(
        stage_multi.model, stage_multi.config, **geometry
    ) == P.expected_geometry(stage_text.model, stage_text.config, **geometry)
    ladders = [
        RM._rotary_layer_ladders(RM.find_rotary(stage.model), text.layer_types, 8)
        for stage in (stage_text, stage_multi)
    ]
    assert torch.allclose(torch.as_tensor(ladders[0]),
                          torch.as_tensor(ladders[1]))
    embed = stage_text.base.embed_tokens
    assert embed.embed_scale.device.type == "cpu"
    assert float(embed.embed_scale) == pytest.approx(embed.scalar_embed_scale)


def test_head_arrays_expand_grouped_query_attention():
    q = torch.arange(1 * 3 * 8).reshape(1, 3, 8).float()
    k = torch.arange(1 * 3 * 4).reshape(1, 3, 4).float()
    q_np, k_np = RM.head_arrays(q, k, head_dim=2, n_heads=4)
    assert q_np.shape == (4, 3, 2) and k_np.shape == (4, 3, 2)
    assert np.array_equal(k_np[0], k_np[1])
    assert np.array_equal(k_np[2], k_np[3])


def test_prompts_are_tokenized_once_by_the_parent():
    class Counting:
        calls = 0
        def __call__(self, text, return_tensors="pt"):
            Counting.calls += 1
            return {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]])}
    payload = P.prompt_payload(Counting(), ["a", "b"], max_tokens=4)
    assert Counting.calls == 2
    assert [row["token_ids"] for row in payload["prompts"]] == [[1, 2, 3, 4]] * 2
    assert payload["prompts"][0]["n_tokens"] == 4
    assert payload["prompt_sha256"] == [TX._sha256_bytes(b"a"), TX._sha256_bytes(b"b")]


def test_read_prompts_refuses_a_hand_edited_token_id(tmp_path):
    class Fixed:
        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]])}

    path = tmp_path / "prompts.json"
    payload = P.prompt_payload(Fixed(), ["a"], 4)
    P.write_prompts(path, payload)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["prompts"][0]["token_ids"][0] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        P.read_prompts(path)


def test_boundary_round_trip_is_exact(tmp_path):
    values = np.arange(1 * 5 * 3, dtype=np.float32).reshape(1, 5, 3) / 7.0
    row = P.write_boundary(tmp_path, after_layer=3, prompt=0,
                           values=values, source_dtype="bfloat16")
    got = P.read_boundary(tmp_path, after_layer=3, prompt=0, n_tokens=5,
                          timeout_s=0.0, producer_rank=0)
    assert np.array_equal(got, values)
    assert row["n_tokens"] == 5 and row["shape"] == [1, 5, 3]


def test_boundary_tamper_is_refused(tmp_path):
    P.write_boundary(tmp_path, after_layer=3, prompt=0,
                     values=np.zeros((1, 5, 3), np.float32), source_dtype="float32")
    path, _ = P.boundary_paths(tmp_path, 3, 0)
    with path.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(RuntimeError, match="hash does not match"):
        P.read_boundary(tmp_path, after_layer=3, prompt=0, n_tokens=5,
                        timeout_s=0.0, producer_rank=0)


def test_boundary_must_match_the_prompt_length(tmp_path):
    P.write_boundary(tmp_path, after_layer=3, prompt=0,
                     values=np.zeros((1, 4, 3), np.float32), source_dtype="float32")
    with pytest.raises(RuntimeError, match="n_tokens"):
        P.read_boundary(tmp_path, after_layer=3, prompt=0, n_tokens=5,
                        timeout_s=0.0, producer_rank=0)


def test_boundary_timeout_names_the_producer(tmp_path):
    with pytest.raises(TimeoutError, match="rank 2.*prompt 1.*after-layer-003"):
        P.read_boundary(tmp_path, after_layer=3, prompt=1, n_tokens=5,
                        timeout_s=0.0, producer_rank=2)


def test_boundary_sees_an_error_marker_written_while_polling(
    tmp_path, monkeypatch
):
    marker = tmp_path / "pipeline" / "rank-0.error.json"

    def fake_sleep(_seconds):
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("producer died", encoding="utf-8")

    monkeypatch.setattr(P.time, "sleep", fake_sleep)
    with pytest.raises(RuntimeError, match="producer failed"):
        P.read_boundary(tmp_path, after_layer=3, prompt=0, n_tokens=5,
                        timeout_s=1.0, producer_rank=0, error_path=marker)


def test_verify_boundary_is_false_for_a_malformed_sidecar(tmp_path):
    P.write_boundary(tmp_path, after_layer=3, prompt=0,
                     values=np.zeros((1, 5, 3), np.float32), source_dtype="float32")
    path, sidecar = P.boundary_paths(tmp_path, 3, 0)
    sidecar.write_text("[]")
    assert P.verify_boundary(tmp_path, 3, 0, 5) is False
    sidecar.write_text(json.dumps({"sha256": TX.sha256_file(path), "n_tokens": None}))
    assert P.verify_boundary(tmp_path, 3, 0, 5) is False


def _one_stage_fixture(tmp_path):
    """The written one-stage plan a resumed stage must reproduce exactly."""
    loaded = _tiny_llama()
    model = loaded.model
    stage = P.build_stage(
        P.DictWeights(model.state_dict(), dtype=torch.float32),
        model.config, 0, 2, device="cpu", dtype=torch.float32,
    )
    prompts = P.prompt_payload(loaded.tokenizer, ["hello"], 5)
    expected = P.expected_geometry(
        model, model.config, model_id="tiny/llama", revision=None,
        prompt_sha256=prompts["prompt_sha256"], max_tokens=5, adapter="flat",
    )
    key = P.run_key(expected, prompts["digest"], "float32")
    plan = P.plan_from_model(
        P.meta_model(model.config, torch.float32), model.config,
        dtype_bytes=4, n_stages=1, max_tokens=5, reserve_bytes=0,
        hbm_bytes=10**9,
    )
    payload = P.plan_payload(
        plan, model_id="tiny/llama", revision=None, dtype="float32",
        max_tokens=5, capture_layers=[0, 1], n_prompts=1,
        prompt_digest=prompts["digest"], n_heads=int(expected["n_heads"]),
        head_dim=int(expected["head_dim"]), xla_version="", expected=expected,
        run_key=key,
    )
    plan = P.write_plan(tmp_path / "plan.json", payload)
    return stage, plan, prompts


def test_expected_manifest_counts_global_layers():
    model = _tiny_llama().model
    stage = P.build_stage(
        P.DictWeights(model.state_dict(), dtype=torch.float32),
        model.config, 1, 2, device="cpu", dtype=torch.float32,
    )
    manifest = TX._expected_manifest(
        RM.Loaded("tiny", stage.model, None), ["hello"], 5
    )
    assert manifest["n_layers"] == 2
    assert len(manifest["freqs_by_layer"]) == 2


def test_expected_manifest_reads_the_live_flat_ladder(monkeypatch):
    class Shim:
        inv_freq = torch.tensor([0.5, 0.25, 0.125, 0.0625])

    monkeypatch.setattr(RM, "find_rotary", lambda model: Shim())
    monkeypatch.setattr(
        RM, "validate_config",
        lambda model: {
            "config_matches_checkpoint": True,
            "checkpoint_inv_freq_found": True,
            "rope_theta_declared": 10000.0,
            "rope_dim": 8,
        },
    )
    monkeypatch.setattr(TX, "inv_freq", lambda dim, theta: np.zeros(dim // 2))
    manifest = TX._expected_manifest(_tiny_llama(), ["hello"], 5)
    assert manifest["freqs_by_layer"][0] == [0.5, 0.25, 0.125, 0.0625]


def test_expected_manifest_refuses_a_ladder_mismatch(monkeypatch):
    monkeypatch.setattr(
        RM, "validate_config",
        lambda model: {
            "config_matches_checkpoint": False,
            "checkpoint_inv_freq_found": True,
        },
    )
    with pytest.raises(RuntimeError, match="rotary ladder"):
        TX._expected_manifest(_tiny_llama(), ["hello"], 5)


def test_resume_skips_a_finished_prompt(tmp_path, monkeypatch):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)

    def boom(*args, **kwargs):
        raise AssertionError("forward called on a finished prompt")

    monkeypatch.setattr(stage.base, "forward", boom)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=True, device="cpu", is_xla=False)


def test_resume_does_not_rewrite_done_chunks(tmp_path, monkeypatch):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    calls = []
    real = TX.write_chunk
    monkeypatch.setattr(
        TX, "write_chunk",
        lambda *a, **k: (calls.append(a), real(*a, **k))[1],
    )
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)
    calls.clear()
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=True, device="cpu", is_xla=False)
    assert calls == []


def test_resume_rewrites_only_the_missing_chunk(tmp_path, monkeypatch):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)
    (tmp_path / "chunks" / "prompt-00" / "layer-000.npz").unlink()
    calls = []
    real = TX.write_chunk
    monkeypatch.setattr(
        TX, "write_chunk",
        lambda *a, **k: (calls.append(a), real(*a, **k))[1],
    )
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=True, device="cpu", is_xla=False)
    assert [call[2] for call in calls] == [0]


def test_stage_refuses_a_plan_mismatch(tmp_path):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    stale = {**plan, "run_key": "0" * 64}
    with pytest.raises(RuntimeError, match="run_key"):
        P.run_stage(stage, stale, prompts, rank=0, out=tmp_path,
                    layers=[0, 1], resume=False, device="cpu", is_xla=False)


def _gemma2_config():
    """Six layers split 3+3: a multi-layer stage with an odd mask offset."""
    return Gemma2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=32,
        sliding_window=4, sliding_window_pattern=2,
    )


def _gemma3_config():
    """Six layers split 3+3; ``_gemma3_text_config`` stays two for geometry."""
    return Gemma3TextConfig(
        num_hidden_layers=6, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        vocab_size=64, max_position_embeddings=32,
        sliding_window=4, sliding_window_pattern=2,
        layer_types=["sliding_attention", "full_attention"] * 3,
    )


def _pythia_config():
    # transformers 5.16.1 stores rotary_pct as
    # rope_parameters["partial_rotary_factor"], so validate_config works.
    return GPTNeoXConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, rotary_pct=0.25,
        max_position_embeddings=32,
    )


def _qwen3_config():
    return Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=32,
    )


def _pipeline_chunks(out, config, tokenizer, *, n_stages=2, model=None,
                     expected_ranges=None):
    """Build a plan, run every stage over the full model's weights, merge."""
    if model is None:
        model_type = str(getattr(config, "model_type", ""))
        if model_type in ("gemma3", "gemma3_text"):
            model = Gemma3ForCausalLM(config).eval()
        else:
            model = AutoModelForCausalLM.from_config(
                config, attn_implementation="eager"
            ).eval()
    max_tokens = tokenizer.n
    prompts = P.prompt_payload(tokenizer, ["hello"], max_tokens)
    adapter = (
        "gemma3"
        if str(config.model_type) in ("gemma3", "gemma3_text")
        else "flat"
    )
    expected = P.expected_geometry(
        model, config, model_id=f"tiny/{config.model_type}", revision=None,
        prompt_sha256=prompts["prompt_sha256"], max_tokens=max_tokens,
        adapter=adapter,
    )
    key = P.run_key(expected, prompts["digest"], "float32")
    plan = P.plan_from_model(
        P.meta_model(config, torch.float32), config, dtype_bytes=4,
        n_stages=n_stages, max_tokens=max_tokens, reserve_bytes=0,
        hbm_bytes=10**9,
    )
    payload = P.plan_payload(
        plan, model_id=f"tiny/{config.model_type}", revision=None,
        dtype="float32", max_tokens=max_tokens,
        capture_layers=list(range(config.num_hidden_layers)), n_prompts=1,
        prompt_digest=prompts["digest"], n_heads=int(expected["n_heads"]),
        head_dim=int(expected["head_dim"]), xla_version="absent",
        expected=expected, run_key=key,
    )
    plan = P.write_plan(out / "plan.json", payload)
    if expected_ranges is not None:
        assert [list(row) for row in plan["ranges"]] == expected_ranges
    weights = P.DictWeights(model.state_dict(), dtype=torch.float32)
    for rank, (lo, hi) in enumerate(plan["ranges"]):
        stage = P.build_stage(
            weights, config, int(lo), int(hi), device="cpu", dtype=torch.float32,
        )
        P.run_stage(
            stage, plan, prompts, rank=rank, out=out, layers=plan["capture_layers"],
            resume=False, device="cpu", is_xla=False,
        )
    return model, P.merge_manifests(out, plan, prompts)


def _assert_matches_live(model, manifest, out, tokenizer):
    live = RM.collect(RM.Loaded("tiny", model, tokenizer), "hello")
    for layer in range(model.config.num_hidden_layers):
        got_q, got_k = TX.load_chunk(manifest, 0, layer, root=out)
        assert np.allclose(got_q, live.q_hat[layer], atol=1e-5, rtol=1e-4)
        assert np.allclose(got_k, live.k_hat[layer], atol=1e-5, rtol=1e-4)
        if not np.array_equal(got_q, live.q_hat[layer]) or not np.array_equal(
            got_k, live.k_hat[layer]
        ):
            print("float32 graph-splitting difference; not byte-identical")


def _two_stage_fixture(tmp_path):
    """The two-stage plan whose rank 1 is deliberately never run."""
    loaded = _tiny_llama()
    model = loaded.model
    stage = P.build_stage(
        P.DictWeights(model.state_dict(), dtype=torch.float32),
        model.config, 0, 1, device="cpu", dtype=torch.float32,
    )
    prompts = P.prompt_payload(loaded.tokenizer, ["hello"], 5)
    expected = P.expected_geometry(
        model, model.config, model_id="tiny/llama", revision=None,
        prompt_sha256=prompts["prompt_sha256"], max_tokens=5, adapter="flat",
    )
    key = P.run_key(expected, prompts["digest"], "float32")
    plan = P.plan_from_model(
        P.meta_model(model.config, torch.float32), model.config,
        dtype_bytes=4, n_stages=2, max_tokens=5, reserve_bytes=0,
        hbm_bytes=10**9,
    )
    payload = P.plan_payload(
        plan, model_id="tiny/llama", revision=None, dtype="float32",
        max_tokens=5, capture_layers=[0, 1], n_prompts=1,
        prompt_digest=prompts["digest"], n_heads=int(expected["n_heads"]),
        head_dim=int(expected["head_dim"]), xla_version="", expected=expected,
        run_key=key,
    )
    plan = P.write_plan(tmp_path / "plan.json", payload)
    return stage, plan, prompts


def test_merge_refuses_conflicting_hashes(tmp_path):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)
    rank = json.loads((tmp_path / "pipeline" / "rank-0.json").read_text())
    rank["chunks"].append({**rank["chunks"][0], "sha256": "0" * 64})
    (tmp_path / "pipeline" / "rank-0.json").write_text(json.dumps(rank))
    with pytest.raises(RuntimeError, match="conflicting"):
        P.merge_manifests(tmp_path, plan, prompts)


def test_merge_drops_a_missing_chunk(tmp_path):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)
    (tmp_path / "chunks" / "prompt-00" / "layer-000.npz").unlink()
    manifest = P.merge_manifests(tmp_path, plan, prompts)
    assert manifest["complete"] is False
    assert len(manifest["chunks"]) == 1


def test_merge_is_incomplete_without_a_rank(tmp_path):
    stage, plan, prompts = _two_stage_fixture(tmp_path)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)
    manifest = P.merge_manifests(tmp_path, plan, prompts)
    assert manifest["complete"] is False
    assert manifest["pipeline"]["missing_ranks"] == [1]


def test_merge_ignores_a_stale_rank(tmp_path):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)
    path = tmp_path / "pipeline" / "rank-0.json"
    rank = json.loads(path.read_text())
    rank["run_key"] = "0" * 64
    path.write_text(json.dumps(rank))
    manifest = P.merge_manifests(tmp_path, plan, prompts)
    assert manifest["complete"] is False
    assert manifest["chunks"] == []
    assert manifest["pipeline"]["missing_ranks"] == [0]


def test_merge_refuses_an_expected_mismatch(tmp_path):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)
    path = tmp_path / "pipeline" / "rank-0.json"
    rank = json.loads(path.read_text())
    rank["expected"] = {**rank["expected"], "n_layers": 99}
    path.write_text(json.dumps(rank))
    with pytest.raises(RuntimeError, match="expected"):
        P.merge_manifests(tmp_path, plan, prompts)


def test_merge_tolerates_a_non_dict_prior_manifest(tmp_path):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=False, device="cpu", is_xla=False)
    (tmp_path / "manifest.json").write_text("[]")
    manifest = P.merge_manifests(tmp_path, plan, prompts)
    assert manifest["complete"] is True
    assert manifest["created_utc"] == manifest["updated_utc"]


def test_pipeline_matches_full_llama(tmp_path):
    model, manifest = _pipeline_chunks(tmp_path, _llama_config(), FixedTokenizer(5))
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(5))


def test_pipeline_matches_full_gemma2(tmp_path):
    model, manifest = _pipeline_chunks(
        tmp_path, _gemma2_config(), FixedTokenizer(12),
        expected_ranges=[[0, 3], [3, 6]])
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(12))


def test_pipeline_matches_full_gemma3(tmp_path):
    model, manifest = _pipeline_chunks(
        tmp_path, _gemma3_config(), FixedTokenizer(12),
        expected_ranges=[[0, 3], [3, 6]])
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(12))


def test_pipeline_matches_full_pythia(tmp_path):
    model, manifest = _pipeline_chunks(tmp_path, _pythia_config(), FixedTokenizer(5))
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(5))


def test_pipeline_matches_full_qwen3(tmp_path):
    model, manifest = _pipeline_chunks(tmp_path, _qwen3_config(), FixedTokenizer(5))
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(5))


def test_merged_manifest_loads_as_an_extracted_loaded(tmp_path):
    """The merge output must feed the campaign's extracted-loader path.

    Every other ``extracted_loaded`` test reads a manifest written by the
    single-process extractor. This one reads the merged pipeline manifest: a
    missing ``prompts``, ``freqs_by_layer`` or geometry key would raise there,
    and a wrong chunk row would break the live comparison.
    """
    model, _manifest = _pipeline_chunks(
        tmp_path, _llama_config(), FixedTokenizer(5))
    assert _manifest["complete"] is True
    loaded = TX.extracted_loaded(tmp_path / "manifest.json")
    got = loaded.collect("hello")
    live = RM.collect(RM.Loaded("tiny", model, FixedTokenizer(5)), "hello")
    for layer in range(model.config.num_hidden_layers):
        assert np.allclose(got.q_hat[layer], live.q_hat[layer],
                           atol=1e-5, rtol=1e-4)
        assert np.allclose(got.k_hat[layer], live.k_hat[layer],
                           atol=1e-5, rtol=1e-4)


def test_one_stage_pipeline_equals_the_extractor(tmp_path):
    model = _tiny_llama().model
    _, manifest = _pipeline_chunks(tmp_path / "pipe", model.config,
                                   FixedTokenizer(5), n_stages=1, model=model)
    TX.extract_from_loaded(RM.Loaded("tiny", model, FixedTokenizer(5)),
                           ["hello"], tmp_path / "direct", max_tokens=5)
    for layer in range(model.config.num_hidden_layers):
        got_q, got_k = TX.load_chunk(manifest, 0, layer, root=tmp_path / "pipe")
        ref_q, ref_k = TX.load_chunk(
            TX.read_manifest(tmp_path / "direct" / "manifest.json"), 0, layer,
            root=tmp_path / "direct")
        assert np.allclose(got_q, ref_q, atol=1e-6, rtol=1e-5)
        assert np.allclose(got_k, ref_k, atol=1e-6, rtol=1e-5)
        if not np.array_equal(got_q, ref_q):
            print("float32 graph-splitting difference; not byte-identical")

