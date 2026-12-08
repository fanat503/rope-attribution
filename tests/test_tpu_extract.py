"""TPU extraction: capture, manifest, resume, and the extracted loader.

The XLA path itself needs a TPU, so these tests exercise the parts that decide
whether the XLA run is trustworthy: the layer hook stores the same tensor the
live adapter measures, the manifest binds prompts and ladders by hash, a
resumed run does not re-capture, and a tampered chunk is refused.

Mutation verdicts
-----------------
* ``test_extracted_vectors_equal_the_live_capture`` fails if the hook stores
  the rotated tensor, a transposed head axis, or a pre-QK-norm tensor.
* ``test_resume_reuses_every_chunk`` fails if the resume key or the hash check
  is wrong, because every chunk is rewritten and the hash count changes.
* ``test_a_tampered_chunk_is_refused`` fails if ``load_chunk`` trusts the path
  without checking the recorded hash.
* ``test_per_layer_ladders_survive_the_round_trip`` fails if Gemma 3's two
  ladders collapse to one in the manifest or in the extracted shim.
* ``test_resume_refuses_a_different_token_budget`` fails if ``max_tokens``
  leaves the resume key, because a smoke run's eight-token chunks are then
  reused by a 512-token extraction and the manifest still says ``complete``.
* ``test_resume_refuses_a_changed_ladder`` fails if the ladder leaves the
  resume key, because a manifest written by an older frequency computation is
  silently carried forward and the measurement divides by a stale ladder.
* ``test_the_cli_reports_an_incomplete_extraction`` fails if a partial run
  exits zero, because a scheduler then treats resumable chunks as a finished
  artifact.
* ``test_a_partial_rope_extraction_keeps_its_rotated_fraction`` fails if the
  extracted shim assumes full RoPE, because a Pythia manifest then reports
  ``partial_rotary_factor = 1.0`` and the row fails its registry check.
* ``test_safetensors_source_reads_only_requested_keys`` detects two mutations.
  Opening a shard in ``__init__`` or ``names`` (ignoring the index) makes
  ``opened`` name both shards.  Reading every tensor in the owning shard rather
  than the requested key leaves ``opened`` correct but makes ``requested``
  contain every key in that shard.  A stage must read only the tensors it
  keeps, so the index maps names to shards without touching the data and
  ``tensor`` asks the handle for exactly one name.
* ``test_pipeline_refuses_a_local_checkpoint`` fails if the ``local:`` refusal
  is removed, because the call then proceeds to the Hub, which rejects the
  ``local:train_303m`` id with ``OSError`` instead of the matched ``ValueError``.
* ``test_pipeline_refuses_cuda`` fails if cuda silently falls back to CPU,
  because the call then fetches ``tiny/llama`` from the Hub and no ``ValueError``
  matching ``cuda`` is raised.
* ``test_pipeline_refuses_transformers_4`` fails if the transformers floor is
  removed, because the call then goes to the Hub and no ``RuntimeError``
  matching ``transformers >= 5`` is raised.
* ``test_apply_sharding_refuses_pipeline`` fails if ``pipeline`` is routed
  through the parameter-sharding path, because that marks tensors instead of
  layers and needs torch_xla before any mode check.
* ``test_pipeline_refuses_an_unknown_adapter`` fails if an adapter string
  outside ``auto``/``flat``/``gemma3`` reaches the stage builder, because the
  plan then records an adapter no stage can honour.
* ``test_pipeline_cli_exits_two_when_incomplete`` fails if the CLI returns 0 for
  an incomplete manifest, because a scheduler then treats resumable chunks as a
  finished artifact.
* ``test_extract_dispatches_to_pipeline`` fails if ``extract`` calls
  ``backend_info`` before dispatching, because the parent then initialises XLA
  before ``xmp.spawn``.
* ``test_run_local_executes_a_saved_checkpoint`` fails if ``run_local`` does not
  build and run its stage, because the merge then has no chunk files
  (``complete`` is false) or the captured q/k differ from the live model.  It is
  the only end-to-end test of the CPU executor; the refusal tests never reach
  it.
* ``test_extract_pipeline_writes_the_plan_before_downloading`` fails if the
  plan or prompts land outside ``out/pipeline/``, if the plan records the
  requested revision instead of the resolved commit, or if the snapshot is
  fetched before the plan is written.
* ``test_write_rank_error_leaves_the_polled_marker`` fails if the shared writer
  stops producing the schema and fields a downstream rank reports on.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from rope_attribution import law_campaign as LC
from rope_attribution import pipeline as P
from rope_attribution import real_model as RM
from rope_attribution import tpu_extract as TX


class StubTokenizer:
    def __call__(self, text, return_tensors="pt"):
        return {"input_ids": torch.tensor([[1, 2, 3, 4, 5]])}


def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
    )
    model = transformers.LlamaForCausalLM(cfg).eval()
    return RM.Loaded("tiny/llama", model, StubTokenizer())


def test_extracted_vectors_equal_the_live_capture(tmp_path) -> None:
    loaded = _tiny_llama()
    manifest = TX.extract_from_loaded(
        loaded, ["hello", "world"], tmp_path, max_tokens=5
    )
    assert manifest["complete"] is True
    assert len(manifest["chunks"]) == 4
    live = RM.collect(loaded, "hello")
    extracted = TX.extracted_loaded(tmp_path / "manifest.json")
    replay = RM.collect(extracted, "hello")
    assert np.array_equal(live.q_hat, replay.q_hat)
    assert np.array_equal(live.k_hat, replay.k_hat)
    assert live.freqs is None and replay.freqs is None


def test_manifest_binds_prompts_and_ladders(tmp_path) -> None:
    loaded = _tiny_llama()
    manifest = TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    assert manifest["schema"] == TX.SCHEMA
    assert manifest["prompt_sha256"] == [
        TX._sha256_bytes(b"hello")
    ]
    assert len(manifest["freqs_by_layer"]) == manifest["n_layers"]
    for chunk in manifest["chunks"]:
        path = tmp_path / chunk["path"]
        assert path.exists()
        assert TX.sha256_file(path) == chunk["sha256"]
    on_disk = json.loads((tmp_path / "manifest.json").read_text())
    assert on_disk["complete"] is True


def test_resume_reuses_every_chunk(tmp_path) -> None:
    loaded = _tiny_llama()
    first = TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    before = {row["path"]: row["sha256"] for row in first["chunks"]}
    second = TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    after = {row["path"]: row["sha256"] for row in second["chunks"]}
    assert before == after
    assert second["complete"] is True


def test_a_tampered_chunk_is_refused(tmp_path) -> None:
    loaded = _tiny_llama()
    manifest = TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    chunk = tmp_path / manifest["chunks"][0]["path"]
    with chunk.open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(RuntimeError, match="hash does not match"):
        TX.load_chunk(manifest, 0, 0, root=tmp_path)


def test_a_missing_chunk_is_re_extracted_on_resume(tmp_path) -> None:
    loaded = _tiny_llama()
    first = TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    missing = tmp_path / first["chunks"][0]["path"]
    missing.unlink()
    second = TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    assert second["complete"] is True
    assert (tmp_path / first["chunks"][0]["path"]).exists()


def test_resume_refuses_a_different_prompt_list(tmp_path) -> None:
    loaded = _tiny_llama()
    TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    with pytest.raises(RuntimeError, match="prompts changed"):
        TX.extract_from_loaded(loaded, ["different"], tmp_path, max_tokens=5)


def test_resume_refuses_a_different_token_budget(tmp_path) -> None:
    loaded = _tiny_llama()
    TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    with pytest.raises(RuntimeError, match="max_tokens"):
        TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=3)


def test_resume_refuses_a_changed_ladder(tmp_path) -> None:
    loaded = _tiny_llama()
    TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["freqs_by_layer"][0][0] *= 2.0
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="freqs_by_layer"):
        TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)


def test_the_cli_reports_an_incomplete_extraction(monkeypatch, tmp_path) -> None:
    partial = {"complete": False, "chunks": [], "n_layers": 2}
    monkeypatch.setattr(TX, "extract", lambda *args, **kwargs: partial)
    assert TX.main(["--model", "tiny/llama", "--out", str(tmp_path)]) == 2


def test_extracted_load_has_the_registry_shape(tmp_path) -> None:
    loaded = _tiny_llama()
    TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    extracted = TX.extracted_loaded(tmp_path / "manifest.json")
    report = RM.validate_config(extracted.model)
    assert report["config_matches_checkpoint"] is True
    assert report["rope_dim"] == 8
    facts = LC.config_facts(extracted.model)
    assert facts["model_type"] == "llama"
    assert facts["head_dim"] == 8
    assert facts["num_key_value_heads"] == 2


def test_a_partial_rope_extraction_keeps_its_rotated_fraction(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    cfg = transformers.GPTNeoXConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        rotary_pct=0.25,
        max_position_embeddings=32,
    )
    model = transformers.GPTNeoXForCausalLM(cfg).eval()
    loaded = RM.Loaded("tiny/pythia", model, StubTokenizer())
    TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    extracted = TX.extracted_loaded(tmp_path / "manifest.json")
    facts = LC.config_facts(extracted.model)
    assert facts["partial_rotary_factor"] == pytest.approx(0.25)
    assert facts["head_dim"] == 8
    assert RM.validate_config(extracted.model)["config_matches_checkpoint"] is True


def test_an_unknown_text_is_refused(tmp_path) -> None:
    loaded = _tiny_llama()
    TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    extracted = TX.extracted_loaded(tmp_path / "manifest.json")
    with pytest.raises(KeyError, match="not part of the extraction"):
        RM.collect(extracted, "another text")


def test_per_layer_ladders_survive_the_round_trip(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Gemma3TextConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        vocab_size=128,
        sliding_window=8,
        sliding_window_pattern=2,
        rope_theta=1_000_000.0,
        rope_local_base_freq=10_000.0,
        rope_scaling={"rope_type": "linear", "factor": 8.0},
    )
    model = transformers.Gemma3ForCausalLM(cfg).eval()
    loaded = RM.Loaded("tiny/gemma3", model, StubTokenizer())
    manifest = TX.extract_from_loaded(loaded, ["hello"], tmp_path, max_tokens=5)
    assert manifest["model_type"] == "gemma3_text"
    assert manifest["layer_types"] == ["sliding_attention", "full_attention"]
    assert len(manifest["freqs_by_layer"]) == 2
    extracted = TX.extracted_loaded(tmp_path / "manifest.json")
    assert RM.validate_config(extracted.model)["config_matches_checkpoint"] is True
    assert np.allclose(extracted.model.rotary_emb.sliding_attention_inv_freq, manifest["freqs_by_layer"][0])


def test_read_manifest_refuses_a_foreign_schema(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError, match="schema"):
        TX.read_manifest(path)


def test_sharding_spec_is_explicit() -> None:
    parameter = torch.zeros(4, 8)
    assert TX.sharding_spec(parameter, "none") == (None, None)
    assert TX.sharding_spec(parameter, "fsdp") == ("x", None)
    with pytest.raises(NotImplementedError, match="column for q/k/v"):
        TX.sharding_spec(parameter, "tp")
    with pytest.raises(ValueError, match="shard mode"):
        TX.sharding_spec(parameter, "auto")


def test_backend_info_is_json_safe() -> None:
    info = TX.backend_info()
    assert info["backend"] in ("cpu", "xla")
    json.dumps(info)


def test_safetensors_source_reads_only_requested_keys(tmp_path, monkeypatch):
    # Save a tiny Llama as two shards plus model.safetensors.index.json.
    from safetensors.torch import save_file

    state = _tiny_llama().model.state_dict()
    shards = {
        "model-00001-of-00002.safetensors": {
            name: tensor for name, tensor in state.items()
            if not name.startswith("model.layers.1.")
        },
        "model-00002-of-00002.safetensors": {
            name: tensor for name, tensor in state.items()
            if name.startswith("model.layers.1.")
        },
    }
    weight_map = {}
    for filename, tensors in shards.items():
        save_file(tensors, str(tmp_path / filename))
        weight_map.update({name: filename for name in tensors})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map})
    )

    opened = []
    requested = []
    real = P._open_safetensors

    class SpyHandle:
        def __init__(self, handle):
            self._handle = handle
            self._entered = None

        def __enter__(self):
            self._entered = self._handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

        def keys(self):
            return self._entered.keys()

        def get_tensor(self, name):
            requested.append(name)
            return self._entered.get_tensor(name)

    def spy_open(path):
        opened.append(Path(path).name)
        return SpyHandle(real(path))

    monkeypatch.setattr(P, "_open_safetensors", spy_open)
    weights = P.SafetensorsWeights(tmp_path, dtype=torch.float32)
    weights.tensor("model.layers.0.self_attn.q_proj.weight")
    assert opened == ["model-00001-of-00002.safetensors"]
    assert requested == ["model.layers.0.self_attn.q_proj.weight"]


def test_pipeline_refuses_a_local_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="own_model.load_own_checkpoint"):
        TX.extract_pipeline("local:train_303m", tmp_path)


def test_pipeline_refuses_cuda(tmp_path):
    with pytest.raises(ValueError, match="cuda"):
        TX.extract_pipeline("tiny/llama", tmp_path, device="cuda")


def test_pipeline_refuses_transformers_4(monkeypatch, tmp_path):
    monkeypatch.setattr(TX, "_transformers_major", lambda: 4)
    with pytest.raises(RuntimeError, match="transformers >= 5"):
        TX.extract_pipeline("tiny/llama", tmp_path)


def test_apply_sharding_refuses_pipeline():
    with pytest.raises(ValueError, match="per layer"):
        TX.apply_sharding(object(), "pipeline")
    with pytest.raises(ValueError, match="per layer"):
        TX.sharding_spec(torch.zeros(4, 8), "pipeline")


def test_pipeline_refuses_an_unknown_adapter(tmp_path):
    with pytest.raises(ValueError, match="adapter"):
        TX.extract_pipeline(
            "tiny/llama", tmp_path, device="cpu", adapter="bogus"
        )


def test_pipeline_cli_exits_two_when_incomplete(monkeypatch, tmp_path):
    partial = {"complete": False, "chunks": [], "n_layers": 2}
    monkeypatch.setattr(TX, "extract_pipeline", lambda *a, **k: partial)
    assert TX.main(["--model", "tiny/llama", "--out", str(tmp_path),
                    "--shard", "pipeline"]) == 2


def test_extract_dispatches_to_pipeline(monkeypatch, tmp_path):
    called = {}

    def boom():
        raise AssertionError("backend_info called before dispatch")

    monkeypatch.setattr(TX, "backend_info", boom)
    monkeypatch.setattr(
        TX,
        "extract_pipeline",
        lambda *a, **k: called.update(a=a, k=k) or {"complete": True},
    )
    TX.extract("tiny/llama", tmp_path, shard="pipeline", n_stages=2)
    assert called["k"]["n_stages"] == 2


def test_run_local_executes_a_saved_checkpoint(tmp_path) -> None:
    loaded = _tiny_llama()
    snapshot = tmp_path / "snapshot"
    loaded.model.save_pretrained(snapshot)
    out = tmp_path / "out"

    payload = P.prompt_payload(loaded.tokenizer, ["hello"], 5)
    meta = P.meta_model(loaded.model.config, torch.float32)
    expected = P.expected_geometry(
        meta,
        loaded.model.config,
        model_id="tiny/llama",
        revision=None,
        prompt_sha256=payload["prompt_sha256"],
        max_tokens=5,
        adapter="flat",
    )
    stage_plan = P.plan_from_model(
        meta,
        loaded.model.config,
        dtype_bytes=4,
        n_stages=1,
        max_tokens=5,
        reserve_bytes=2_000_000_000,
        hbm_bytes=16_000_000_000,
    )
    plan = P.write_plan(
        out / "plan.json",
        P.plan_payload(
            stage_plan,
            model_id="tiny/llama",
            revision=None,
            dtype="float32",
            max_tokens=5,
            capture_layers=[0, 1],
            n_prompts=1,
            prompt_digest=payload["digest"],
            n_heads=4,
            head_dim=8,
            xla_version="",
            expected=expected,
            run_key=P.run_key(expected, payload["digest"], "float32"),
        ),
    )
    P.run_local(
        plan,
        payload,
        snapshot,
        out,
        dtype="float32",
        layers=[0, 1],
        resume=False,
        timeout_s=0.0,
    )
    manifest = P.merge_manifests(out, plan, payload)
    assert manifest["complete"] is True
    live = RM.collect(loaded, "hello")
    for layer in range(2):
        q, k = TX.load_chunk(manifest, 0, layer, root=out)
        assert np.allclose(q, live.q_hat[layer], atol=1e-5, rtol=1e-4)
        assert np.allclose(k, live.k_hat[layer], atol=1e-5, rtol=1e-4)


def test_extract_pipeline_writes_the_plan_before_downloading(monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    cfg = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
    )
    commit = "0123456789abcdef0123456789abcdef01234567"
    cfg._commit_hash = commit
    events = []

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda *a, **k: (events.append("config"), cfg)[1],
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: (events.append(("tokenizer", k.get("revision"))),
                         StubTokenizer())[1],
    )
    monkeypatch.setattr(
        hub,
        "snapshot_download",
        lambda *a, **k: (
            events.append(("download", k.get("revision"))),
            str(tmp_path / "snapshot"),
        )[1],
    )
    monkeypatch.setattr(
        P, "run_local", lambda *a, **k: events.append("run_local")
    )
    real_write_plan = P.write_plan

    def write_plan(path, payload):
        events.append("plan")
        return real_write_plan(path, payload)

    monkeypatch.setattr(P, "write_plan", write_plan)

    manifest = TX.extract_pipeline(
        "tiny/llama", tmp_path / "out", device="cpu"
    )

    plan_path = tmp_path / "out" / "pipeline" / "plan.json"
    prompts_path = tmp_path / "out" / "pipeline" / "prompts.json"
    assert plan_path.exists()
    assert prompts_path.exists()
    assert not (tmp_path / "out" / "plan.json").exists()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    assert plan["revision"] == commit
    assert events == [
        "config",
        ("tokenizer", commit),
        "plan",
        ("download", commit),
        "run_local",
    ]
    assert manifest["complete"] is False


def test_write_rank_error_leaves_the_polled_marker(tmp_path):
    P.write_rank_error(tmp_path, 3, (6, 9), RuntimeError("boom"))
    marker = json.loads(
        (tmp_path / "pipeline" / "rank-3.error.json").read_text(
            encoding="utf-8"
        )
    )
    assert marker["schema"] == "rope_attribution/tpu_extract_error/v1"
    assert marker["rank"] == 3
    assert marker["stage"] == [6, 9]
    assert marker["exception"] == "RuntimeError"
    assert marker["message"] == "boom"
