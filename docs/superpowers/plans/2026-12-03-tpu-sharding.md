# TPU Pipeline Sharding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `--shard pipeline` extract Q/K from a checkpoint whose full bf16 weights exceed one v5e chip, by keeping one contiguous layer range per process and passing hidden states through file boundaries.

**Architecture:** The parent builds a meta-device model only to measure geometry, writes a fit-checked stage plan, tokenises once, downloads the pinned snapshot, then launches one worker per stage. Each worker builds only its local layers on `meta`, materialises their weights from safetensors, runs the native Hugging Face base forward over the full-length layer list with `SkipLayer` placeholders, captures pre-RoPE Q/K, and writes a float32 boundary for the next stage. The parent merges rank manifests into the existing `rope_attribution/tpu_extract/v1` manifest.

**Tech Stack:** Python 3.10, PyTorch 2.13 (CPU locally), `transformers` 5.16, `safetensors` 0.8, `torch_xla` on the TPU host, pytest, ruff.

**Spec:** `docs/superpowers/specs/2026-12-02-tpu-sharding-design.md` (approved). Read it with this plan; the plan does not repeat the rationale for rejected designs.

## Global Constraints

- CPU-only tests. No test imports `torch_xla`; the XLA launcher is `# pragma: no cover` and is smoke-tested by the owner.
- The pipeline requires `transformers >= 5`; the existing single-process extractor keeps its wider support. Refuse 4.x before loading weights.
- Inference only: `eval()`, `requires_grad_(False)`, `torch.no_grad()`. No training import, optimizer or backward.
- `--shard none` remains the default. `--shard tp` remains refused. `--shard fsdp` stays for compatibility and its docstring says it does not lower the load peak.
- Every new test carries a mutation verdict in its module or test docstring: which source mutation fails it and why that detector is right.
- No `skip`, no `xfail`, no `--no-verify`; never weaken or delete a test.
- `ruff check .` clean; line length 88; Python 3.10.
- Commit with explicit paths only; never `git add -A`. One commit per task, after its tests and lint pass.
- No paper changes and no new paper number: the sharding work produces no new measurement.
- The own 303M checkpoint is out of scope; `--shard pipeline` refuses a `local:` model id.
- Architecture scope is fixed: Llama/SmolLM/own-303M-like, Pythia/GPT-NeoX, Qwen3, Gemma 2 and Gemma 3. Pure RoPE only: flat `default` (including a partial width such as Pythia's 25%) and per-layer `default`/`linear` (Gemma 3). Flat `llama3`, YaRN, dynamic/NTK, LongRoPE, flat `linear`, per-layer partial rotation and non-RoPE models are refused. Mistral/Mixtral and a Llama-3.1/YaRN adapter are separate cards, not part of this plan.

## Review Focus

1. A flat `rope_type` other than `default` (Llama-3.1 `llama3`) must be refused from the config, before any weight download. A silent fallback to the theta ladder produces plausible wrong numbers.
2. A stage split that cuts across a Gemma 2/3 sliding/full-attention boundary must keep the global layer index, or the wrong mask is applied and the boundary is off by order 1.
3. A resume after changing the stage split must reuse chunks at the same `(prompt, layer)`, while a changed prompt list, ladder or dtype must invalidate them.
4. A missing or corrupted boundary must name the producing rank, prompt and path and abort; it must never hang or silently reuse stale hidden states.
5. A stage whose estimated peak exceeds the chip must be refused before download, naming the stage and its largest tensors; a worker whose live HBM limit is lower must refuse too.

## File Structure

- `projects/rope_attribution/pipeline.py` (new): stage planning, meta model, weight sources, stage builder, prompts, boundaries, `run_stage`, merge, local/XLA launchers. One module because every piece shares the plan and boundary formats; it is built in four ordered tasks.
- `projects/rope_attribution/real_model.py` (modify): add `head_arrays`, the shared GQA-expanding shaper used by both extractors.
- `projects/rope_attribution/tpu_extract.py` (modify): shared chunk writer, `_expected_manifest` fixes, CLI flags, `extract_pipeline`, `extract` dispatch.
- `tests/test_tpu_pipeline.py` (new): every pipeline test except the safetensors-source and `head_arrays` tests, which live in `tests/test_tpu_extract.py` next to the existing extractor tests.
- `README.md`, `docs/LAW_CAMPAIGN.md`, `real_model_requirements.txt`: document the mode, the smoke commands and the version floor.

**Test helpers.** `tests/test_tpu_pipeline.py` defines these once at the top and
every task's tests reuse them: `_llama_config()` (2 layers, hidden 32, 4 heads,
2 KV heads, head_dim 8), `_gemma2_config()` and `_gemma3_config()` (4 layers,
sliding_window 4, pattern 2; Gemma 3 adds the 1M/10k per-type ladders and the
linear factor 8), `_pythia_config()` (2 layers, `rotary_pct=0.25`),
`_qwen3_config()` (2 layers, per-head QK-norm), `_tiny_llama()` (a `RM.Loaded`
of the Llama model with a `FixedTokenizer(5)`), `FixedTokenizer(n)` (returns
`arange(1, n+1)` as one batch), `_weights(model=None)` (a `DictWeights` over
`model.state_dict()`), `_one_stage_fixture(tmp_path) -> (Stage, plan, prompts)`
and `_two_stage_fixture(tmp_path)` built from `plan_payload` and
`prompt_payload`, and the end-to-end helpers `_pipeline_chunks(...)` and
`_assert_matches_live(...)` described in Task 6. The safetensors test lives in
`tests/test_tpu_extract.py` and builds its own two-shard checkpoint with
`safetensors.torch.save_file`.

---

### Task 1: Stage planning and the fit gate

**Files:**
- Create: `projects/rope_attribution/pipeline.py`
- Create: `tests/test_tpu_pipeline.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `StagePlan`, `plan_stages(...)`, `enforce_fit(plan)`.

```python
@dataclass(frozen=True)
class StagePlan:
    ranges: tuple[tuple[int, int], ...]      # [lo, hi) per stage
    stage_bytes: tuple[int, ...]
    peak_bytes: tuple[int, ...]
    activation_bytes: int
    reserve_bytes: int
    hbm_bytes: int
    fits: bool
    largest: tuple[tuple[tuple[str, int], ...], ...] = ()

def plan_stages(
    layer_bytes: Sequence[int],
    embed_bytes: int,
    *,
    n_stages: int,
    activation_bytes: int,
    reserve_bytes: int,
    hbm_bytes: int,
) -> StagePlan: ...

def enforce_fit(plan: StagePlan) -> None: ...
```

`plan_stages` uses a dynamic programme over suffixes: `cost[i][s]` is the
smallest possible maximum stage weight for layers `i..n-1` split into `s`
non-empty contiguous stages; the embedding is added to the stage that starts at
layer 0. Reconstruct forward, choosing the **smallest** `j` that preserves the
optimum, so a heavy embedding moves layers off stage 0. `peak_bytes[r] =
stage_bytes[r] + activation_bytes + reserve_bytes`; `fits` is the conjunction
of `peak <= hbm`. `enforce_fit` raises `MemoryError` naming the first failing
stage, its peak, the limit, the reserve, and the stage's `largest` entries when
present.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_tpu_pipeline.py -q`
Expected: collection error, `pipeline` has no `plan_stages`.

- [ ] **Step 3: Implement `StagePlan`, `plan_stages`, `enforce_fit` in `projects/rope_attribution/pipeline.py`**

Validate `len(layer_bytes) == n_layers`, `1 <= n_stages <= n_layers`, and
non-negative byte counts. `enforce_fit` is a no-op when `plan.fits` is true.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_tpu_pipeline.py -q`
Expected: 5 passed.

- [ ] **Step 5: Verify the mutation verdicts**

Copy `pipeline.py` to `.tmp`, apply each mutation, run the named test, restore
with `shutil.copyfile`, and compare SHA-256:

- drop the last layer or overlap two ranges -> `test_plan_ranges_cover_every_layer_once` fails;
- replace the DP with `n_layers // n_stages` -> `test_plan_balances_a_heavy_embedding` fails;
- remove the stage-count guard -> `test_plan_refuses_more_stages_than_layers` fails;
- remove the reserve or the `peak > hbm` comparison -> `test_plan_refuses_a_stage_over_hbm` fails;
- choose the largest first-stage `j` -> `test_plan_tie_break_gives_stage_zero_fewer_layers` fails.

- [ ] **Step 6: Commit**

```bash
git add projects/rope_attribution/pipeline.py tests/test_tpu_pipeline.py
git commit -m "Add the pipeline stage planner and fit gate"
```

---

### Task 2: Meta geometry, rope gate, and the plan file

**Files:**
- Modify: `projects/rope_attribution/pipeline.py`
- Modify: `tests/test_tpu_pipeline.py`

**Interfaces:**
- Consumes: `StagePlan`, `plan_stages` from Task 1.
- Produces: `check_rope_type(config)`, `plan_from_model(...)`, `expected_geometry(...)`, `run_key(...)`, `plan_payload(...)`, `write_plan(path, payload)`, `read_plan(path)`, `canonical_json`, `plan_sha256`.

```python
def check_rope_type(config: Any) -> None: ...

def plan_from_model(
    meta_model: Any,
    config: Any,
    *,
    dtype_bytes: int,
    n_stages: int,
    max_tokens: int,
    reserve_bytes: int,
    hbm_bytes: int,
) -> StagePlan: ...

def expected_geometry(
    model: Any,
    config: Any,
    *,
    model_id: str,
    revision: str | None,
    prompt_sha256: Sequence[str],
    max_tokens: int,
    adapter: str,
) -> dict: ...

def run_key(expected: Mapping[str, Any], prompt_digest: str, dtype: str) -> str: ...

def plan_payload(
    plan: StagePlan,
    *,
    model_id: str,
    revision: str | None,
    dtype: str,
    max_tokens: int,
    capture_layers: Sequence[int],
    n_prompts: int,
    prompt_digest: str,
    n_heads: int,
    head_dim: int,
    xla_version: str,
    expected: Mapping[str, Any],
    run_key: str,
) -> dict: ...

def write_plan(path: str | Path, payload: dict) -> dict: ...
def read_plan(path: str | Path) -> dict: ...
```

`check_rope_type` reads `rope_parameters` (falling back to `rope_scaling`). A
flat block is accepted only when `rope_type == "default"`. A per-layer block is
accepted only when every entry is a dict with `rope_type` in `{"default",
"linear"}`. The error names the offending type; it does not silently fall back.

`plan_from_model` locates the base tower through the same adapters Task 3 will
use (`base_model`, `embedding`, `final_norm`), sums
`parameter.numel() * dtype_bytes` per decoder layer, charges the embedding to
stage 0, and estimates activations as
`4*T*hidden*dtype_bytes + n_heads*T*T*dtype_bytes + T*intermediate*dtype_bytes`
at `T = max_tokens`. It excludes the LM head (`lm_head`, or `embed_out` on an
older GPT-NeoX wrapper) and the final norm, which are deleted before the
forward. It fills `largest` with the three largest parameter names per stage.

`expected_geometry` mirrors `_expected_manifest` without reading the
checkpoint: it instantiates the live rotary module's own class from the config,
exactly as `build_stage` does, and reads the rebuilt buffers, so the plan's
`freqs_by_layer` is bit-identical to the stage's. It takes `n_layers` from
`config.num_hidden_layers`, the head geometry and `qk_norm` presence from the
model's attention modules, and the prompt hashes as given. It is called on the
meta model before the download; `run_stage` must reproduce the same block from
the built stage. `run_key` is
`sha256(canonical_json({"expected": expected, "prompt_digest": prompt_digest,
"dtype": dtype}))`.

`plan_payload` adds `schema = "rope_attribution/tpu_pipeline_plan/v1"`,
`created_utc`, `model_id`, `revision`, `dtype`, `max_tokens`, `n_stages`,
`capture_layers`, `n_prompts`, `prompt_digest`, `estimated_chunk_bytes`,
`torch_xla`, `expected`, `run_key`, and the `StagePlan` fields.
`estimated_chunk_bytes =
n_prompts * len(capture_layers) * 2 * n_heads * max_tokens * head_dim * 4`.
`write_plan` adds `plan_sha256` over `canonical_json` of the payload without
that key and writes atomically; `read_plan` recomputes and refuses a mismatch.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_tpu_pipeline.py -q`
Expected: `AttributeError: module ... has no attribute 'check_rope_type'`.

- [ ] **Step 3: Implement the helpers in `pipeline.py`**

Add the family adapters `base_model(wrapper)`, `embedding(base)`,
`final_norm(base)` here; Task 3 reuses them. `base_model` accepts
`wrapper.model`, `wrapper.gpt_neox` or `wrapper.transformer` and requires
`.layers`; anything else raises `ValueError`, never a guess. `plan_from_model`
uses the adapters, not hard-coded names.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_tpu_pipeline.py -q`
Expected: 9 passed.

- [ ] **Step 5: Verify the mutation verdicts**

- remove the rope-type check -> `test_plan_refuses_an_unsupported_rope_type_before_download` fails;
- include `lm_head` or the final norm in the sum -> `test_plan_excludes_the_lm_head` fails;
- hard-code `n_heads=1` or omit `freqs_by_layer` in `expected_geometry` -> `test_expected_geometry_reads_the_model_geometry` fails;
- omit `capture_layers` from the payload -> the tamper test still passes, so additionally assert `payload["capture_layers"] == [0, 1]`; then omitting it fails;
- write `plan_sha256` over the payload including itself -> `read_plan` cannot reproduce the digest.

- [ ] **Step 6: Commit**

```bash
git add projects/rope_attribution/pipeline.py tests/test_tpu_pipeline.py
git commit -m "Plan stages from the meta model and gate the rope type"
```

---

### Task 3: Weight sources and the stage builder

**Files:**
- Modify: `projects/rope_attribution/pipeline.py`
- Modify: `tests/test_tpu_pipeline.py`
- Modify: `tests/test_tpu_extract.py` (safetensors-source test only)

**Interfaces:**
- Consumes: `base_model`, `embedding`, `final_norm`, `check_rope_type` from Task 2.
- Produces: `Weights`, `DictWeights`, `SafetensorsWeights`, `resolve_weight`, `SkipLayer`, `Stage`, `meta_model`, `build_stage`.

```python
class Weights(Protocol):
    def names(self) -> set[str]: ...
    def tensor(self, name: str) -> Any: ...

class DictWeights:
    def __init__(self, state: Mapping[str, Any], *, dtype: Any) -> None: ...

class SafetensorsWeights:
    def __init__(self, path: str | Path, *, dtype: Any) -> None: ...

def resolve_weight(weights: Weights, name: str) -> Any: ...

class SkipLayer(nn.Module):
    def forward(self, hidden_states: Any, *args: Any, **kwargs: Any) -> Any: ...

@dataclass
class Stage:
    model: Any
    base: Any
    real_layers: dict[int, Any]
    config: Any
    lo: int
    hi: int
    device: Any

def meta_model(config: Any, dtype: Any) -> Any: ...

def build_stage(
    weights: Weights,
    config: Any,
    lo: int,
    hi: int,
    *,
    device: Any,
    dtype: Any,
    planned_bytes: int | None = None,
) -> Stage: ...
```

`resolve_weight` tries the exact name first, then for a name under `model.`
the multimodal prefixes `model.language_model.` and `language_model.`. A name
that resolves nowhere raises `RuntimeError` listing the candidates; it is never
skipped.

`SafetensorsWeights` reads `model.safetensors.index.json` when present and
otherwise maps every `*.safetensors` file in the directory (or the single file
given). `names()` is cached. `tensor(name)` opens only the shard that owns the
name through the module-level `_open_safetensors(path)` seam, reads that one
tensor and casts it to `dtype`. `DictWeights` casts on read and keeps the
mapping.

`meta_model` builds under `with torch.device("meta")`. For
`model_type in ("gemma3", "gemma3_text")` it calls
`Gemma3ForCausalLM(text_config)`; otherwise
`AutoModelForCausalLM.from_config(text_config,
attn_implementation="eager", dtype=dtype)`.

`build_stage` follows spec §4.3 exactly:

1. build the wrapper on `meta`, locate the base tower, and record
   `names = {id(module): name for name, module in wrapper.named_modules()}`;
2. save `real_layers = {i: base.layers[i] for i in range(lo, hi)}`, then replace
   every other entry of the **full-length** `base.layers` with `SkipLayer()`;
3. replace the final norm with `nn.Identity()`, set the LM head
   (`wrapper.lm_head` and, when present, `wrapper.embed_out`) to `None`, and set
   the embedding module to `None` when `lo > 0`;
4. rebuild the rotary module with `type(old_rotary)(config)` and put it back at
   the same module path;
5. for stage 0's embedding and each real layer, build
   `{key: resolve_weight(weights, f"{prefix}.{key}") for key in
   module.state_dict()}` and call
   `module.load_state_dict(state, strict=False, assign=True)`; raise on any
   missing or unexpected key;
6. materialise `embed_scale` from `scalar_embed_scale` where present;
7. refuse if any parameter or buffer is still on `meta`; then call
   `_move_to(wrapper, device)` once, then `eval()` and
   `requires_grad_(False)`;
8. refuse if any tensor is not on `device`, if `real_layers` is not exactly
   `lo..hi-1`, if actual parameter bytes exceed `planned_bytes`, or if
   `real_model.validate_config(base)["config_matches_checkpoint"] is not True`.

**Honest limit.** Step 4 rebuilds the rotary ladder from the config, so the
`validate_config` check in step 8 compares the rebuilt buffer with the config,
not with the checkpoint's stored buffer. The checkpoint's `inv_freq` is
non-persistent and absent from the safetensors, so the stage builder cannot see
it without materialising the checkpoint's rotary module. The real protection
against a flat non-default rope type is the pre-download `check_rope_type`
gate; the single-process `_expected_manifest` reads the live buffer (Task 5).
A future adapter that loads the rotary module alone would close the remaining
gap. The monkeypatched test pins the builder's refusal path, not a
checkpoint-ladder detection.

- [ ] **Step 1: Write the failing tests**

```python
def test_meta_model_keeps_every_parameter_on_meta():
    model = P.meta_model(_llama_config(), torch.float32)
    assert all(p.device.type == "meta" for p in model.parameters())
    assert all(b.device.type == "meta" for b in model.buffers())

def test_stage_keeps_only_local_decoder_layers():
    model = _tiny_llama().model
    stage = P.build_stage(P.DictWeights(model.state_dict(), dtype=torch.float32),
                          model.config, 1, 2, device="cpu", dtype=torch.float32)
    assert set(stage.real_layers) == {1}
    assert isinstance(stage.base.layers[0], P.SkipLayer)
    assert stage.base.layers[1] is stage.real_layers[1]
    assert stage.model.lm_head is None
    assert stage.base.embed_tokens is None
    assert isinstance(stage.base.norm, torch.nn.Identity)

def test_stage_preserves_gemma_global_mask_index():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Gemma2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=32,
        sliding_window=4, sliding_window_pattern=2)
    full = transformers.Gemma2ForCausalLM(cfg).eval()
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
    monkeypatch.setattr(P, "_move_to",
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
```

The safetensors test goes in `tests/test_tpu_extract.py`:

```python
def test_safetensors_source_reads_only_requested_keys(tmp_path, monkeypatch):
    # Save a tiny Llama as two shards plus model.safetensors.index.json.
    opened = []
    real = P._open_safetensors
    monkeypatch.setattr(P, "_open_safetensors",
                        lambda path: (opened.append(Path(path).name), real(path))[1])
    weights = P.SafetensorsWeights(tmp_path, dtype=torch.float32)
    weights.tensor("model.layers.0.self_attn.q_proj.weight")
    assert opened == ["model-00001-of-00002.safetensors"]
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py -q`
Expected: `AttributeError` for the missing builder names; the safetensors test
fails because `SafetensorsWeights` does not exist.

- [ ] **Step 3: Implement the weight sources and `build_stage`**

Use `module.state_dict()` for the key set so persistent buffers are included
and non-persistent ones such as `embed_scale` are not requested. Use the
pre-replacement `named_modules()` map for the checkpoint prefix, not a
hard-coded family name. The rotary replacement must target the live module's
own path so Pythia's `gpt_neox.rotary_emb` and Gemma's `model.rotary_emb` both
work.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py -q`
Expected: all pass, including the existing extractor tests.

- [ ] **Step 5: Verify the mutation verdicts**

- build the meta model on CPU -> `test_meta_model_keeps_every_parameter_on_meta` fails;
- leave a non-local real layer in place -> `test_stage_keeps_only_local_decoder_layers` fails;
- slice `base.layers` instead of using `SkipLayer` -> `test_stage_preserves_gemma_global_mask_index` fails with a difference of order 1;
- remove the `_move_to` call -> `test_stage_moves_every_tensor_to_the_device` sees no move;
- use `strict=False` without the missing-key check -> `test_stage_refuses_a_missing_weight` passes silently and fails;
- load the full state dict -> `test_stage_requests_no_remote_weight` sees non-local or `lm_head` names;
- accept `config_matches_checkpoint is False` -> `test_stage_refuses_a_failed_config_validation` fails;
- load every tensor in the shard -> `test_safetensors_source_reads_only_requested_keys` sees both shards.

- [ ] **Step 6: Commit**

```bash
git add projects/rope_attribution/pipeline.py tests/test_tpu_pipeline.py tests/test_tpu_extract.py
git commit -m "Build a sharded stage from meta with local weights only"
```

---

### Task 4: Shared chunk geometry, prompts, and boundaries

**Files:**
- Modify: `projects/rope_attribution/real_model.py`
- Modify: `projects/rope_attribution/tpu_extract.py`
- Modify: `projects/rope_attribution/pipeline.py`
- Modify: `tests/test_tpu_pipeline.py`
- Modify: `tests/test_tpu_extract.py`

**Interfaces:**
- Consumes: nothing from earlier tasks except the module layout.
- Produces: `real_model.head_arrays(q, k, head_dim, n_heads)`, `tpu_extract.write_chunk(out, prompt, layer, q, k)`, `pipeline.prompt_payload`, `write_prompts`, `read_prompts`, `boundary_paths`, `write_boundary`, `read_boundary`, `verify_boundary`.

```python
def head_arrays(q: Any, k: Any, head_dim: int, n_heads: int
                ) -> tuple[np.ndarray, np.ndarray]: ...

def write_chunk(out: str | Path, prompt: int, layer: int,
                q: np.ndarray, k: np.ndarray) -> dict: ...

def prompt_payload(tokenizer: Any, prompts: Sequence[str], max_tokens: int) -> dict: ...
def write_prompts(path: str | Path, payload: dict) -> None: ...
def read_prompts(path: str | Path) -> dict: ...

def boundary_paths(root: str | Path, after_layer: int, prompt: int
                   ) -> tuple[Path, Path]: ...
def write_boundary(root: str | Path, *, after_layer: int, prompt: int,
                   values: Any, source_dtype: str) -> dict: ...
def read_boundary(root: str | Path, *, after_layer: int, prompt: int,
                  n_tokens: int, timeout_s: float, producer_rank: int,
                  error_path: str | Path | None = None) -> np.ndarray: ...
def verify_boundary(root: str | Path, after_layer: int, prompt: int,
                    n_tokens: int) -> bool: ...
```

`head_arrays` is the one shaper both extraction paths use. It takes the
`(1, T, H*head_dim)` projections, expands grouped-query keys by repeating each
key head `n_heads // n_kv_heads` times, and returns float32
`(n_heads, T, head_dim)` arrays. It raises on a non-multiple head count.

`write_chunk` is the existing writer extracted from `extract_from_loaded`:
atomic compressed `.npz` with `schema`, `q`, `k`, and a row with `prompt`,
`layer`, relative `path`, `sha256`, `q_shape`, `k_shape`, `n_tokens`.
`extract_from_loaded` switches to `RM.head_arrays` plus `TX.write_chunk`; its
existing tests are the equivalence contract.

`prompt_payload` tokenises each text exactly once with the supplied tokenizer,
truncates to `max_tokens`, and records `index`, `sha256`, `n_chars`,
`token_ids`, `n_tokens`. It writes
`schema = "rope_attribution/tpu_pipeline_prompts/v1"`, `max_tokens`,
`prompt_sha256`, `prompts`, and `digest`, where `digest = sha256(canonical_json(
{"max_tokens": max_tokens, "prompts": rows}))`. `read_prompts` recomputes the
digest and refuses a mismatch, so a hand-edited prompt file cannot change the
token ids behind the run key.

`write_boundary` stores float32 `(1, T, H)` values with `schema`,
`values`, `n_tokens`, `hidden_size`, `after_layer`, `prompt`, `source_dtype`;
the `.npz` is written first, atomically, and the sidecar last, with `path`,
`sha256`, `shape`, `n_tokens`. `read_boundary` polls for the sidecar every
0.2 s until `timeout_s`, raises immediately if the producer's error marker
exists, verifies the hash and `n_tokens`, and names the producer rank, prompt
and path on timeout. `verify_boundary` is the non-blocking resume check.

- [ ] **Step 1: Write the failing tests**

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py -q`
Expected: `AttributeError` for `head_arrays`, `write_chunk`, `prompt_payload`,
`write_boundary`, `read_boundary`.

- [ ] **Step 3: Implement `head_arrays` and `write_chunk`, then switch `extract_from_loaded` to them**

Keep the existing chunk schema and row keys byte-for-byte. Run
`tests/test_tpu_extract.py` immediately after the switch; the live-vs-extracted
equality test is the detector for a transposed head axis or a lost GQA
expansion.

- [ ] **Step 4: Implement prompts and boundaries in `pipeline.py`**

Use `TX.sha256_file` and a local atomic JSON writer. `pipeline.py` imports
`tpu_extract as TX` at module scope for `sha256_file`, `write_chunk` and
`SCHEMA`. `tpu_extract.py` imports `pipeline` only **inside**
`extract_pipeline`, never at module scope, so the cycle is broken in the one
direction that matters. Do not add a module-scope `import pipeline` to
`tpu_extract.py`; the import test in Task 7 would still pass, but the module
would deadlock on a cold import.

- [ ] **Step 5: Run the tests to verify they pass**

Run: `python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py -q`
Expected: all pass.

- [ ] **Step 6: Verify the mutation verdicts**

- drop the GQA expansion -> `test_head_arrays_expand_grouped_query_attention` fails with a shape mismatch;
- store the boundary as float16 or truncate it -> `test_boundary_round_trip_is_exact` fails;
- trust the path without the sidecar hash -> `test_boundary_tamper_is_refused` passes the tampered file;
- accept any `n_tokens` -> `test_boundary_must_match_the_prompt_length` fails;
- omit the producer from the timeout message -> `test_boundary_timeout_names_the_producer` fails;
- retokenise inside a stage -> impossible through this interface; the counting test pins the parent's one call.

- [ ] **Step 7: Commit**

```bash
git add projects/rope_attribution/real_model.py projects/rope_attribution/tpu_extract.py projects/rope_attribution/pipeline.py tests/test_tpu_pipeline.py tests/test_tpu_extract.py
git commit -m "Share chunk shaping and add prompt and boundary formats"
```

---

### Task 5: The expected manifest, `run_stage`, and resume

**Files:**
- Modify: `projects/rope_attribution/tpu_extract.py`
- Modify: `projects/rope_attribution/pipeline.py`
- Modify: `tests/test_tpu_pipeline.py`
- Modify: `tests/test_tpu_extract.py`

**Interfaces:**
- Consumes: `Stage`, `build_stage`, `prompt_payload`, `read_boundary`, `write_boundary`, `verify_boundary`, `write_chunk`.
- Produces: `tpu_extract._expected_manifest(loaded, prompts, max_tokens, *, prompt_sha256=None)`, `pipeline.run_stage(...)`, `pipeline.read_rank(path)`.

```python
def _expected_manifest(
    loaded: RM.Loaded,
    prompts: Sequence[str],
    max_tokens: int,
    *,
    prompt_sha256: Sequence[str] | None = None,
) -> dict: ...

def run_stage(
    stage: Stage,
    plan: dict,
    prompts: dict,
    *,
    rank: int,
    out: str | Path,
    layers: Sequence[int],
    resume: bool = True,
    device: Any = "cpu",
    is_xla: bool = False,
    timeout_s: float = 0.0,
) -> dict: ...
```

`_expected_manifest` changes, all in `tpu_extract.py`:

- `n_layers = int(getattr(loaded.model.config, "num_hidden_layers", len(attns)))`;
  a stage advertises the whole model, not its local slice.
- for a flat model, `freqs` comes from the live
  `RM.find_rotary(loaded.model).inv_freq`, tiled to `n_layers` rows. The config
  ladder is no longer the source of truth. A missing rotary module is an error.
- `prompt_sha256`, when supplied, replaces hashing `prompts`; the pipeline has
  the hashes but not the text.
- the `config_matches_checkpoint is not True` gate raises `RuntimeError` before
  capture, so `extract_from_loaded` gets the same protection as the pipeline.

`run_stage` writes `pipeline/rank-{rank}.json` with
`schema = "rope_attribution/tpu_extract_rank/v1"`, `rank`, `range`,
`run_key`, `plan_sha256`, `expected`, `dtype`, `backend`, `chunks`,
`boundaries`. It builds `expected` with
`TX._expected_manifest(RM.Loaded(plan["model_id"], stage.model, None,
revision=plan["revision"]), [], plan["max_tokens"],
prompt_sha256=prompts["prompt_sha256"])`, and refuses if `expected` disagrees
with `plan["expected"]` or if
`P.run_key(expected, prompts["digest"], dtype) != plan["run_key"]`. It also
verifies the plan digest and its assigned range before doing any work. For each
prompt it:

1. skips only when the output boundary and every selected local chunk exist and
   hash-match; a missing boundary forces a recompute. A skipped prompt keeps its
   boundary row and chunk rows; a partially recomputed prompt rewrites only the
   chunks whose file is missing or hash-mismatched and keeps the rows that are
   still valid;
2. rank 0 passes `input_ids` (it owns the embedding); rank > 0 reads the
   previous stage's boundary with the prompt's `n_tokens`, and passes
   `inputs_embeds`; both pass explicit `position_ids`;
3. runs `stage.base(...)` inside `torch.no_grad()`, with `use_cache=False`,
   `return_dict=True`; calls `xm.mark_step()` when `is_xla`;
4. registers pre-hooks only on the local selected layers' attention modules,
   using `RM.attention_modules(stage.real_layers[global_layer])[0]`; the hook
   calls `RM._qkv_projector(module)(x)` and stores the returned device tensors,
   and the CPU copies happen after the forward;
5. writes each newly captured chunk through `TX.write_chunk` and the boundary
   after `hi - 1` through `write_boundary`, then rewrites the rank manifest
   atomically.

Reusable chunks are found by scanning every `rank-*.json` with the same
`run_key`, not by the current `plan_sha256`; this is what lets a changed stage
split reuse a chunk at the same `(prompt, layer)`. The current plan digest is
recorded in the new rank manifest for provenance.

On a catchable exception it writes
`pipeline/rank-{rank}.error.json` with
`schema = "rope_attribution/tpu_extract_error/v1"`, `rank`, `stage`,
`exception`, `message`, `timestamp`, and re-raises.

- [ ] **Step 1: Write the failing tests**

```python
def test_expected_manifest_counts_global_layers():
    model = _tiny_llama().model
    stage = P.build_stage(P.DictWeights(model.state_dict(), dtype=torch.float32),
                          model.config, 1, 2, device="cpu", dtype=torch.float32)
    manifest = TX._expected_manifest(RM.Loaded("tiny", stage.model, None), ["hello"], 5)
    assert manifest["n_layers"] == 2
    assert len(manifest["freqs_by_layer"]) == 2

def test_expected_manifest_reads_the_live_flat_ladder(monkeypatch):
    class Shim:
        inv_freq = torch.tensor([0.5, 0.25, 0.125, 0.0625])
    monkeypatch.setattr(RM, "find_rotary", lambda model: Shim())
    monkeypatch.setattr(RM, "validate_config", lambda model: {
        "config_matches_checkpoint": True, "checkpoint_inv_freq_found": True,
        "rope_theta_declared": 10000.0, "rope_dim": 8})
    monkeypatch.setattr(TX, "inv_freq", lambda dim, theta: np.zeros(dim // 2))
    manifest = TX._expected_manifest(_tiny_llama(), ["hello"], 5)
    assert manifest["freqs_by_layer"][0] == [0.5, 0.25, 0.125, 0.0625]

def test_expected_manifest_refuses_a_ladder_mismatch(monkeypatch):
    monkeypatch.setattr(RM, "validate_config", lambda model: {
        "config_matches_checkpoint": False, "checkpoint_inv_freq_found": True})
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
    monkeypatch.setattr(TX, "write_chunk",
                        lambda *a, **k: (calls.append(a), real(*a, **k))[1])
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
    monkeypatch.setattr(TX, "write_chunk",
                        lambda *a, **k: (calls.append(a), real(*a, **k))[1])
    P.run_stage(stage, plan, prompts, rank=0, out=tmp_path,
                layers=[0, 1], resume=True, device="cpu", is_xla=False)
    assert [call[2] for call in calls] == [0]

def test_stage_refuses_a_plan_mismatch(tmp_path):
    stage, plan, prompts = _one_stage_fixture(tmp_path)
    stale = {**plan, "run_key": "0" * 64}
    with pytest.raises(RuntimeError, match="run_key"):
        P.run_stage(stage, stale, prompts, rank=0, out=tmp_path,
                    layers=[0, 1], resume=False, device="cpu", is_xla=False)
```

`_one_stage_fixture` builds a 2-layer tiny Llama, a one-stage plan from
`plan_payload`, and a one-prompt payload; it is shared by the resume tests.
The plan's `expected` and `run_key` are computed by the fixture with
`P.expected_geometry` and `P.run_key`, so `run_stage`'s consistency gate is
exercised rather than bypassed.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py -q`
Expected: `_expected_manifest` still reports `n_layers == 1` for the stage,
and `run_stage` does not exist.

- [ ] **Step 3: Fix `_expected_manifest`, then implement `run_stage`**

Read the live flat ladder through `RM._as_numpy(rot.inv_freq)`; do not call
`inv_freq(rope_dim, theta)`. Keep `config_layer_frequencies` as the validation
target inside `RM.validate_config`, not as the stored source. The hook must
store the tensor the projector returns; do not call `.cpu()` inside it.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py -q`
Expected: all pass, including the existing extractor tests.

- [ ] **Step 5: Verify the mutation verdicts**

- use `len(attention_modules)` for `n_layers` -> `test_expected_manifest_counts_global_layers` fails;
- rebuild the flat ladder from `theta` -> `test_expected_manifest_reads_the_live_flat_ladder` sees zeros;
- accept `config_matches_checkpoint is False` -> `test_expected_manifest_refuses_a_ladder_mismatch` fails;
- ignore the boundary/chunk check on resume -> `test_resume_skips_a_finished_prompt` calls the poisoned forward;
- always call `write_chunk` -> `test_resume_does_not_rewrite_done_chunks` sees calls;
- rewrite every chunk on a partial recompute -> `test_resume_rewrites_only_the_missing_chunk` sees two calls;
- ignore `plan["run_key"]` -> `test_stage_refuses_a_plan_mismatch` passes.

- [ ] **Step 6: Commit**

```bash
git add projects/rope_attribution/tpu_extract.py projects/rope_attribution/pipeline.py tests/test_tpu_pipeline.py tests/test_tpu_extract.py
git commit -m "Run a stage, capture local layers, and resume per prompt"
```

---

### Task 6: Manifest merge and end-to-end equivalence

**Files:**
- Modify: `projects/rope_attribution/pipeline.py`
- Modify: `tests/test_tpu_pipeline.py`

**Interfaces:**
- Consumes: `run_stage`, `read_rank`, `write_boundary`, `TX.load_chunk`.
- Produces: `merge_manifests(out, plan, prompts) -> dict`, `read_rank(path) -> dict`.

```python
def read_rank(path: str | Path) -> dict: ...

def merge_manifests(
    out: str | Path,
    plan: dict,
    prompts: dict,
) -> dict: ...
```

`merge_manifests` reads every `pipeline/rank-*.json` and keeps only rows
whose `run_key` matches `plan["run_key"]`; every kept `expected` block must
equal `plan["expected"]`, so a stale rank from a different prompt list,
tokenisation or ladder is ignored rather than mixed in. `plan_sha256` is
recorded for provenance but is **not** a filter, because spec §4.7 says the
stage count and ranges are not part of the key and a chunk at
`(prompt, layer)` means the same thing regardless of which stage produced it.
It unions chunks by `(prompt, layer)` and verifies each
file hash; a missing file drops the row and makes the merged manifest
incomplete, while two rows for the same key with different hashes raise
`RuntimeError`. It computes `complete` from the chunks and the plan's
`capture_layers`, writes `missing_ranks`, and emits the existing
`rope_attribution/tpu_extract/v1` manifest with the `sharding` and `pipeline`
blocks from spec §4.6. `read_manifest` and `extracted_loaded` stay unchanged.

- [ ] **Step 1: Write the failing tests**

```python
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

def test_pipeline_matches_full_llama(tmp_path):
    model, manifest = _pipeline_chunks(tmp_path, _llama_config(), FixedTokenizer(5))
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(5))

def test_pipeline_matches_full_gemma2(tmp_path):
    model, manifest = _pipeline_chunks(tmp_path, _gemma2_config(), FixedTokenizer(12))
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(12))

def test_pipeline_matches_full_gemma3(tmp_path):
    model, manifest = _pipeline_chunks(tmp_path, _gemma3_config(), FixedTokenizer(12))
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(12))

def test_pipeline_matches_full_pythia(tmp_path):
    model, manifest = _pipeline_chunks(tmp_path, _pythia_config(), FixedTokenizer(5))
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(5))

def test_pipeline_matches_full_qwen3(tmp_path):
    model, manifest = _pipeline_chunks(tmp_path, _qwen3_config(), FixedTokenizer(5))
    _assert_matches_live(model, manifest, tmp_path, FixedTokenizer(5))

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
```

`_assert_matches_live` compares each layer's chunk with `live = RM.collect(
loaded, "hello")`, using `live.q_hat[layer]` and `live.k_hat[layer]` at
`atol=1e-5, rtol=1e-4`, and prints whether the arrays are byte-identical.
`_pipeline_chunks(out, config, tokenizer, *, n_stages=2, model=None)` builds
the model when `model is None`, builds the plan, runs every stage with
`DictWeights(model.state_dict())`, and returns `(model, merged_manifest)`. For
Gemma 2/3 the config sets `sliding_window=4`, `sliding_window_pattern=2`, and
the tokenizer returns 12 tokens, so the test crosses the sliding/full
boundary. `_two_stage_fixture(tmp_path)` is the same 2-layer Llama as
`_one_stage_fixture` but with a two-stage plan, used only by the
missing-rank test.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_tpu_pipeline.py -q`
Expected: `merge_manifests` does not exist; the family tests fail at the first
missing helper.

- [ ] **Step 3: Implement `read_rank` and `merge_manifests`**

Use `TX.SCHEMA` for the merged manifest and keep `sharding`/`pipeline` as
extra blocks. Verify every chunk hash with `TX.sha256_file` before keeping the
row. Write the merged manifest atomically; a partially written manifest must
never be observable.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_tpu_pipeline.py -q`
Expected: all pass. The five family tests are the numeric contract; a wrong
layer offset, a sliced layer list, a skipped QK-norm, a skipped embedding scale
or a wrong fused-QKV split fails at least one of them with differences of order
1.

- [ ] **Step 5: Verify the mutation verdicts**

- last-writer-wins on a hash conflict -> `test_merge_refuses_conflicting_hashes` fails;
- keep a row whose file is gone -> `test_merge_drops_a_missing_chunk` reports `complete=True`;
- mark complete from partial coverage -> `test_merge_is_incomplete_without_a_rank` fails;
- merge every rank regardless of `run_key` -> `test_merge_ignores_a_stale_rank` sees chunks and `complete=True`;
- slice `base.layers` in the builder -> `test_pipeline_matches_full_gemma2/3` fail with order-1 differences;
- skip QK-norm -> `test_pipeline_matches_full_gemma3` and `test_pipeline_matches_full_qwen3` fail;
- use a contiguous fused-QKV split -> `test_pipeline_matches_full_pythia` fails;
- use a different forward path in the pipeline -> `test_one_stage_pipeline_equals_the_extractor` fails.

- [ ] **Step 6: Commit**

```bash
git add projects/rope_attribution/pipeline.py tests/test_tpu_pipeline.py
git commit -m "Merge rank manifests and prove stage equivalence on five families"
```

---

### Task 7: CLI, local executor, and the XLA launcher

**Files:**
- Modify: `projects/rope_attribution/tpu_extract.py`
- Modify: `projects/rope_attribution/pipeline.py`
- Modify: `tests/test_tpu_pipeline.py`
- Modify: `tests/test_tpu_extract.py`

**Interfaces:**
- Consumes: `plan_payload`, `read_plan`, `write_plan`, `prompt_payload`, `read_prompts`, `write_prompts`, `enforce_fit`, `build_stage`, `run_stage`, `merge_manifests`, `SafetensorsWeights`, `check_rope_type`.
- Produces: `tpu_extract.extract_pipeline(...)`, `pipeline.run_local(...)`, `pipeline.run_xla(...)`, `pipeline.xla_present()`, `pipeline.xla_version()`.

```python
def extract_pipeline(
    model_id: str,
    out: str | Path,
    *,
    revision: str | None = None,
    prompts: Sequence[str] = RM.DEFAULT_PROMPTS,
    max_tokens: int = 512,
    layers: Sequence[int] | None = None,
    dtype: str = "float32",
    device: str = "auto",
    adapter: str = "auto",
    resume: bool = True,
    n_stages: int | None = None,
    hbm_gb: float = 16.0,
    reserve_gb: float = 2.0,
    timeout_s: float = 3600.0,
) -> dict: ...

def run_local(plan: dict, prompts: dict, snapshot: str | Path, out: str | Path,
              *, dtype: str, layers: Sequence[int], resume: bool,
              timeout_s: float) -> None: ...

def run_xla(plan: dict, prompts: dict, snapshot: str | Path, out: str | Path,
            *, dtype: str, layers: Sequence[int], resume: bool,
            timeout_s: float) -> None: ...

def extract(
    model_id: str,
    out: str | Path,
    *,
    revision: str | None = None,
    prompts: Sequence[str] = RM.DEFAULT_PROMPTS,
    max_tokens: int = 512,
    layers: Sequence[int] | None = None,
    dtype: str = "float32",
    device: str = "auto",
    adapter: str = "auto",
    resume: bool = True,
    shard: str = "none",
    n_stages: int | None = None,
    hbm_gb: float = 16.0,
    reserve_gb: float = 2.0,
    timeout_s: float = 3600.0,
) -> dict: ...
```

`extract_pipeline` refuses, in this order and before any download:

- a `local:` model id, pointing at `own_model.load_own_checkpoint`;
- `device="cuda"`, because there is no GPU stage launcher;
- `transformers` older than 5;
- an `--adapter` value that disagrees with the config (`gemma3` vs. a flat
  config or the reverse);
- a config whose flat rope type is not `default`, or whose per-layer type is
  not `default`/`linear` (via `check_rope_type`);
- a config that `RM.unsupported_architecture(text_config)` refuses (for
  example Gemma 4's mixed head dimensions or shared KV state);
- a plan whose `peak_bytes[rank]` exceeds `hbm_bytes` (via `enforce_fit`).

It then tokenises the prompts once, writes `prompts.json`, builds the meta
model, computes `expected = P.expected_geometry(...)` and
`run_key = P.run_key(expected, prompts["digest"], dtype)`, writes `plan.json`,
downloads the pinned snapshot, runs the stages, and merges. `n_stages=None`
resolves to 8 on XLA and 1 on CPU; an explicit value is validated by
`plan_stages`. `xla_present()` uses `importlib.util.find_spec`, so the parent
never initialises XLA before `xmp.spawn`. `device="auto"` resolves
to XLA only when `torch_xla` is importable **and** `PJRT_DEVICE=TPU` or
`TPU_NAME` is set; otherwise CPU, so a developer machine with `torch_xla`
installed but no TPU does not accidentally take the XLA path. The runbook
passes `--device xla` explicitly.

`run_local` builds each stage from `SafetensorsWeights(snapshot)` in rank order
and calls `run_stage`; it is the CPU correctness path, not a memory claim.
`run_xla` imports `torch_xla.distributed.xla_multiprocessing` **inside** the
function, after the plan is written, and calls
`xmp.spawn(_worker, nprocs=n_stages, start_method="spawn")`; the parent never
imports torch_xla at module scope. Each worker calls `xm.xla_device()`, reads
`xm.get_memory_info()`, re-checks its `peak_bytes` against
`min(bytes_limit, plan["hbm_bytes"])`, builds its stage, and runs it. A worker
that fails writes `rank-{r}.error.json` and exits nonzero. If a stage raises,
`extract_pipeline` still calls `merge_manifests` on the ranks that finished and
returns the incomplete manifest; the CLI exits 2. It never retries with fewer
stages to make the run look complete.

`extract` dispatches to `extract_pipeline` **before** `backend_info()`, so a
pipeline run does not initialise XLA in the parent. `apply_sharding(...,
"pipeline")` and `sharding_spec(..., "pipeline")` raise `ValueError`:
pipeline sharding is per layer, not per parameter.

- [ ] **Step 1: Write the failing tests**

```python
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
    monkeypatch.setattr(TX, "extract_pipeline",
                        lambda *a, **k: called.update(a=a, k=k) or {"complete": True})
    TX.extract("tiny/llama", tmp_path, shard="pipeline", n_stages=2)
    assert called["k"]["n_stages"] == 2
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py -q`
Expected: `extract_pipeline` and `_transformers_major` do not exist; the
sharding test sees the old `ValueError` text.

- [ ] **Step 3: Implement the CLI and launchers**

Add `_transformers_major()` as a small seam returning
`int(transformers.__version__.split(".")[0])`. Add the flags
`--shard pipeline`, `--pipeline-stages`, `--pipeline-hbm-gb`,
`--pipeline-reserve-gb`, `--pipeline-timeout-s` with the spec defaults. Keep
`--smoke` meaning two captured layers, eight tokens, one prompt; it still runs
every decoder layer.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py -q`
Expected: all pass. The XLA launcher is `# pragma: no cover`; only its
importability and the refusal paths are tested on CPU.

- [ ] **Step 5: Verify the mutation verdicts**

- remove the `local:` refusal -> `test_pipeline_refuses_a_local_checkpoint` fails;
- silently fall back from cuda to CPU -> `test_pipeline_refuses_cuda` fails;
- remove the transformers floor -> `test_pipeline_refuses_transformers_4` fails;
- route `pipeline` through `apply_sharding` -> `test_apply_sharding_refuses_pipeline` fails;
- return 0 for an incomplete manifest -> `test_pipeline_cli_exits_two_when_incomplete` fails;
- call `backend_info()` before dispatching -> `test_extract_dispatches_to_pipeline` raises `backend_info called before dispatch`.

- [ ] **Step 6: Commit**

```bash
git add projects/rope_attribution/tpu_extract.py projects/rope_attribution/pipeline.py tests/test_tpu_pipeline.py tests/test_tpu_extract.py
git commit -m "Add the pipeline CLI, local executor, and XLA launcher"
```

---

### Task 8: Documentation, test counts, and the final gate

**Files:**
- Modify: `README.md`
- Modify: `docs/LAW_CAMPAIGN.md`
- Modify: `docs/superpowers/specs/2026-12-02-tpu-sharding-design.md`
- Modify: `real_model_requirements.txt`
- Modify: `tests/test_readme_claims.py` only if its literal needs the new count (it reads the README, so normally only `README.md` changes).

**Interfaces:**
- Consumes: the finished CLI from Task 7.
- Produces: no code; the runbook and the honest status boundary.

- [ ] **Step 1: Update `README.md`**

Add one paragraph under the extractor section: `--shard pipeline` keeps one
contiguous layer range per process, plans before downloading, refuses a stage
over the per-chip HBM limit, and passes hidden states through float32 `.npz`
boundaries. State that `--shard fsdp` still exists but does **not** lower the
load peak, and that `--shard tp` is refused. Add the two smoke commands from
spec §9.1. Update the test count after collection (Step 3).

- [ ] **Step 2: Update `docs/LAW_CAMPAIGN.md` §11 and `real_model_requirements.txt`**

§11 gains a "Pipeline sharding" subsection: the plan-before-weights rule, the
`plan.json`/`prompts.json`/`rank-*.json`/boundary formats, the 8-stage default
on XLA, the transformers >= 5 floor, and the owner-run smoke order
(CPU Pythia-160M, TPU Pythia-160M, Qwen3-8B, then the gated rows). Record that
Llama-3.1-8B is blocked by its flat `llama3` rope type, not by sharding, and
that the own 303M is out of scope. `real_model_requirements.txt` gains a
comment that the pipeline path requires `transformers >= 5` while the
single-process extractor keeps its wider floor.

Correct spec §10's sentence that the stage-level check refuses a checkpoint
whose live buffer disagrees with its config: the builder rebuilds the rotary
from config, so the check is builder consistency. The pre-download rope-type
gate and the single-process live-ladder read are the real protections. Record
this as a limitation in `docs/LAW_CAMPAIGN.md` §11, not as a guarantee.

- [ ] **Step 3: Collect the test count and update the README literal**

Run: `python -m pytest --collect-only -q`
Expected: the last line is `<N> tests collected`; put `N` into the README's
`pytest -q` comment and the `tests/` line. Then run
`python -m pytest tests/test_readme_claims.py -q`; it must pass, because it
re-collects and compares the literal.

- [ ] **Step 4: Run the focused suite**

Run:

```
python -m pytest tests/test_tpu_pipeline.py tests/test_tpu_extract.py tests/test_readme_claims.py tests/test_law_campaign.py -q
```

Expected: all pass. Then run `ruff check .`; expected `All checks passed!`.

- [ ] **Step 5: Run the full suite once**

Run: `python -m pytest -q`
Expected: all pass, with the documented skips for the torch-only module. If a
pre-existing failure appears, report it with the failing node id; do not
weaken a test to make the suite green.

- [ ] **Step 6: Commit**

```bash
git add README.md docs/LAW_CAMPAIGN.md docs/superpowers/specs/2026-12-02-tpu-sharding-design.md real_model_requirements.txt
git commit -m "Document the pipeline sharding mode and its smoke path"
```

- [ ] **Step 7: Owner-run verification (not local)**

The owner runs, in order:

```
python -m rope_attribution.tpu_extract --model EleutherAI/pythia-160m \
  --revision 50f5173d932e8e61f858120bcb800b97af589f46 \
  --out /tmp/extract-pythia-pipeline --dtype bfloat16 --device xla \
  --shard pipeline --pipeline-stages 2 --smoke
```

then the same command with eight stages and no `--smoke`, then Qwen3-8B-Base
with revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`. The plan must print a
per-stage peak below 16 GB before the download. A failure on the real slice is
reported with the stage number, the plan's `peak_bytes`, and
`xm.get_memory_info()`; it is not worked around by silently reducing the stage
count.

---

## Self-Review

**Spec coverage.** §4.1 topology -> Tasks 1, 3, 6, 7; §4.2 plan/fit ->
Tasks 1-2; §4.3 builder -> Task 3; §4.4 run -> Task 5; §4.5 boundaries ->
Task 4; §4.6 merge -> Task 6; §4.7 resume -> Task 5; §5 formats -> Tasks 2, 4,
6; §6 CLI -> Task 7; §7 correctness -> Tasks 3, 5, 6; §8 tests -> each task;
§9 runbook -> Task 8; §10 honesty -> Task 8 and the constraints; §11 order ->
Tasks 1-8.

**Type consistency.** `StagePlan` is returned by both `plan_stages` and
`plan_from_model`; `expected_geometry` returns the same block shape as
`_expected_manifest`; `plan_payload` carries `expected` and `run_key`;
`run_stage` recomputes both from the built stage and refuses a mismatch;
`merge_manifests` takes the same plan dict and the prompts dict. `write_chunk`
returns the chunk row used by both extractors. `read_boundary` returns a numpy
array; `run_stage` converts it to a device tensor once.

**Review Focus tests.** Each of the five lines has an owning test:
(1) `test_plan_refuses_an_unsupported_rope_type_before_download`;
(2) `test_stage_preserves_gemma_global_mask_index` and the Gemma family
equivalence tests; (3) `test_resume_skips_a_finished_prompt`,
`test_resume_does_not_rewrite_done_chunks`,
`test_resume_rewrites_only_the_missing_chunk`, `test_stage_refuses_a_plan_mismatch`
and the merge tests; (4) `test_boundary_tamper_is_refused`,
`test_boundary_must_match_the_prompt_length` and
`test_boundary_timeout_names_the_producer`; (5)
`test_plan_refuses_a_stage_over_hbm` and the worker re-check in Task 7.

**Spec tension resolved.** Spec §4.6 says the merge filters rank manifests by
`run_key` **and** `plan_sha256`, while §4.7 says the stage count and ranges are
not part of the key and a chunk at `(prompt, layer)` is split-independent.
Those cannot both hold when the split changes, because `plan_sha256` covers
`ranges`. The plan follows §4.7 for chunk reuse (filter by the plan's
`run_key`, require `expected == plan["expected"]`, record the digest for
provenance) and follows §4.6 for the merged `sharding` block (the current
plan's ranges and peaks). Storing `expected` and `run_key` in `plan.json` is
what makes the filter well-defined; the alternative is to make a changed split
a new run, which would discard valid chunks.

**Known limitation.** The stage builder's `validate_config` check cannot see a
checkpoint's non-persistent rotary buffer, because the builder rebuilds the
rotary from config before loading weights. The pre-download rope-type gate and
the single-process live-ladder read are the real protections; Task 8 corrects
spec §10 and records this in the campaign docs.

**Proportion.** The plan pins interfaces, exact test assertions and mutation
verdicts; it does not transcribe the implementation bodies. The one algorithm
that is spelled out is the dynamic programme, because the tie-break is a
decision the tests cannot infer.

## Execution Handoff

The plan is complete. Before implementation, choose the execution method:

- **Subagent-driven** - one fresh worker per task, a fresh reviewer between
  tasks, then a whole-branch review. Best when the stage builder and the XLA
  launcher need independent scrutiny; costs a fresh context per task.
- **Native** - implement every task in this session, then one fresh review of
  the whole branch. Cheaper and faster; the plan already carries the interfaces
  and the mutation verdicts.

For this plan I recommend **subagent-driven**, because Task 3 (the stage
builder) and Task 7 (the XLA launcher) are the two places where a plausible,
finite, wrong result is most expensive, and an independent reviewer catches a
mask or weight-prefix mistake before the next task builds on it. The XLA
launcher itself still needs the owner's real-slice smoke; no local test can
replace it.
