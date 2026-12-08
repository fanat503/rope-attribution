# TPU pipeline sharding for QK extraction

**Status:** proposed, awaiting owner review. No implementation until this
document is approved.

**Scope:** `projects/rope_attribution/tpu_extract.py` and a new
`projects/rope_attribution/pipeline.py`, for the Hugging Face checkpoint path.
The own 303M checkpoint is out of scope: it is small enough for one chip and
keeps using `own_model.load_own_checkpoint`.

## 1. The problem

`--shard fsdp` is applied **after** `real_model.load_model` has materialised the
whole checkpoint. On a v5e-8 slice each of the eight processes therefore peaks
at the full model before sharding starts: an 8B checkpoint is about 16 GB in
bfloat16, already the whole HBM of one chip, and a 14B checkpoint cannot start.
Sharding after load does not reduce peak memory; it only changes the layout of
memory that has already been allocated.

The target is one TPU v5e-8 slice: eight chips, 16 GB HBM each, 128 GB
aggregate, one host. The extraction must keep each chip's peak below 16 GB,
keep the numbers identical to the native model, and be resumable.

## 2. Decision

Split the **decoder layers** across the eight processes, build each process's
stage on the `meta` device from the config, materialise only that stage's
weights from safetensors, and run the **native Hugging Face block forward** for
the local layers. Hidden states cross stage boundaries through small `.npz`
files, not through device-to-device collectives.

Each of the eight processes holds one stage for the whole run, so the complete
model is resident across the slice. Within a stage, prompts are processed in
order; a stage reads the previous stage's boundary, runs its local layers,
captures Q/K, and writes its own boundary. The parent process builds only a
meta-device model to measure the geometry; it never materialises weights. It
computes the memory plan, tokenises the prompts once, launches the workers, and
merges their manifests.

The plan is checked **before any weight shard is downloaded**. A split whose
estimated per-chip peak, including a 2 GB reserve, exceeds the HBM limit is
refused with the stage number, its estimated bytes, and its largest tensors.

## 3. Why this design

### 3.1 Rejected: FSDP after load

The current `--shard fsdp` path. Peak memory is the full model per process
because `apply_sharding` runs after `from_pretrained(...).to(device)`. It cannot
make an 8B/14B checkpoint fit on v5e-8. It stays in the CLI for compatibility,
and its docstring will say that it does not lower the load peak.

### 3.2 Rejected: XLA FSDP / SPMD

`XlaFullyShardedDataParallel` is training-oriented: it all-gathers a layer
before its forward and is built around an optimizer loop. Integrating it with
the Hugging Face loader, the extraction hooks and a pinned revision is more
risk than the pipeline, and it does not remove the need to load the checkpoint
correctly. `torch_xla`'s SPMD path (`mark_sharding`, `xr.use_spmd`) is designed
for one program replicated over devices, not for eight processes that each run
a different subgraph. The existing `apply_sharding` already assumes SPMD;
using it for the pipeline would mix two topologies.

### 3.3 Rejected: tensor parallelism

Tensor parallelism uses all chips at once and would be faster, but it needs a
different rule for every projection (column for q/k/v/gate/up, row for o/down),
plus fused QKV for Pythia, GQA, and Gemma 3's two ladders. One wrong rule
produces plausible, finite, wrong numbers, which is the failure mode this
project explicitly refuses. It cannot be validated without the TPU, and the
pipeline already fits the target models with margin.

### 3.4 Rejected: device `send`/`recv` ring

The short design proposed a ring of `torch.distributed`/`xm.send` calls. On
closer inspection it is dominated by file boundaries for this workload:

* the XLA backend implements `send`/`recv` through `collective_permute`, a
  collective, and warns that individual send/recv is inefficient; native
  `xm.send`/`xm.recv` is point-to-point but adds XLA graph and token ordering
  complexity and couples every rank in lockstep;
* a boundary tensor is `(1, T, hidden)` in float32: about 8 MiB at `T=512`,
  `hidden=4096`. For the campaign's eight prompts and eight stages the whole
  boundary directory is about 0.5 GiB, against a 2.8 GB stage load;
* file boundaries make stages independent. A stage can be rerun alone, a
  preemption loses at most the prompt in flight, and a changed stage split can
  reuse any boundary at the same layer index;
* all eight processes still hold their stages and run concurrently; after the
  pipeline fills, they work on different prompts, so the aggregate 128 GB is
  used exactly as with a ring, without lockstep sends.

The cost is one host round-trip per stage boundary. It is negligible here and
buys resumability and testability on CPU.

### 3.5 Rejected: `device_map="auto"` / accelerate

Accelerate has no XLA device map, may keep a CPU copy, and its placement is not
tied to a pre-registered memory plan. The pipeline's placement is explicit and
checked.

## 4. Architecture

### 4.1 Process topology

One parent process and eight workers on one host:

```
parent: read config -> build meta model -> rope-type gate
        -> tokenise prompts once -> write prompts.json
        -> plan + fit gate -> write plan.json (carries the prompt digest)
        -> refuse if any stage does not fit
        -> download the pinned snapshot
        -> spawn workers 0..n_stages-1 (xmp.spawn on XLA)
        -> wait -> merge rank manifests -> write manifest.json

worker r: read plan.json + prompts.json -> build stage r -> for each prompt:
            read boundary[lo-1, p]  (r > 0)
            run the native HF base forward through the global layer list
            capture Q/K for the selected layers that are local to this stage
            write chunks and rank manifest
            write boundary[hi-1, p]
        -> write rank-<r>.json
```

The parent tokenises once so every stage uses identical token ids; the prompt
file also carries each text's SHA-256 for the manifest. No stage holds the
tokenizer, and stage 0 cannot silently truncate differently from the others.

On XLA, `xmp.spawn(..., nprocs=n_stages)` is the same launcher already used by
`tpu_launch.py`. Each worker gets its own chip through `xm.xla_device()`. On
CPU, `run_local` executes the same `run_stage` function sequentially, one stage
at a time; it is a correctness and smoke path, not a memory claim.

The stage count defaults to 8 on XLA (the `TPU_V5E8` chip count) and 1 on CPU;
`--pipeline-stages` overrides it for a smoke run or a smaller slice, and may
not exceed the number of decoder layers. The parent uses the preset's chip
count rather than querying the XLA runtime, because it must not initialise XLA
before `xmp.spawn`. A one-stage run is the full model through the stage builder
and is used to prove the builder against the existing extractor.

### 4.2 Plan before weights

`pipeline.plan_stages` is pure arithmetic over per-layer byte counts:

```python
plan_stages(
    layer_bytes: Sequence[int],   # one entry per decoder layer
    embed_bytes: int,
    *,
    n_stages: int,
    activation_bytes: int,
    reserve_bytes: int,
    hbm_bytes: int,
) -> StagePlan
```

It assigns contiguous layer ranges that cover every layer exactly once and
minimises the maximum stage weight. The embedding is charged to stage 0. The
optimisation is a small dynamic program over `n_layers <= 256` and
`n_stages <= 16`; ties prefer the smaller first-stage range, so a heavy
embedding moves layers off stage 0 instead of overloading it. The result is a
`StagePlan` with `ranges`, `stage_bytes`, `peak_bytes`, `fits`, and the inputs
that produced them.

`pipeline.plan_from_model(meta_model, config, dtype_bytes, ...)` walks the
module tree, sums `parameter.numel() * dtype_bytes` per decoder layer and for
the embedding, and estimates activations as:

```
hidden in/out:        4 * T * hidden * dtype_bytes
eager score matrix:   n_heads * T * T * dtype_bytes
MLP intermediate:     T * intermediate * dtype_bytes
```

The `lm_head` and the final norm are excluded because both are deleted before
the forward; charging them would inflate stage 0 for no reason. The sum is
conservative (it does not assume fusion) and is dominated by the reserve in
every target configuration. The plan records the estimate, not a measured peak.

`stage_bytes[r]` is the parameter bytes of stage `r`. The fit quantity is

```
activation_bytes = the estimate above, evaluated at max_tokens
peak_bytes[r]    = stage_bytes[r] + activation_bytes + reserve_bytes
```

so a single comparison `peak_bytes[r] <= hbm_bytes` covers weights,
activations and the reserve.

The plan is written to `out/pipeline/plan.json` with schema
`rope_attribution/tpu_pipeline_plan/v1`, a SHA-256 of its canonical JSON, the
resolved revision, dtype, `max_tokens`, `n_stages`, `ranges`, `stage_bytes`,
`peak_bytes`, `hbm_bytes`, `reserve_bytes`, `activation_bytes`,
`estimated_chunk_bytes`, the prompt-file digest, and the `torch_xla` version.
Workers read it and refuse to run if their assigned range or plan digest
disagrees.

**Fit gate.** If any `peak_bytes[r] > hbm_bytes`, the parent raises
`MemoryError` before `snapshot_download`. The message names the stage, its
estimated bytes, the limit, the reserve, and the three largest parameters in
that stage. `--pipeline-hbm-gb` defaults to 16.0 (v5e per chip);
`--pipeline-reserve-gb` defaults to 2.0. The parent uses the configured limit
and does **not** call `xm.xla_device()` before `xmp.spawn`: initialising the
XLA runtime in the parent and then spawning eight workers is an avoidable
failure mode. After `xm.xla_device()`, each worker reads
`xm.get_memory_info()["bytes_limit"]` and re-checks `peak_bytes[rank]` against
the smaller of that value and the plan's `hbm_bytes`; a stage that does not fit
is refused and its error marker aborts the downstream stages. If the query is
unavailable, the configured limit is used and the plan says so.

**Rope-type gate before download.** The plan also refuses a config this
adapter cannot represent as a pure rotation: a flat `rope_parameters` block
whose `rope_type` is not `default`, and a per-layer block whose type is not
`default` or `linear`. This catches a flat `llama3`/YaRN checkpoint from the
config alone, before 16 GB is downloaded. The checkpoint-level
`config_matches_checkpoint` gate in §4.3 remains the second line of defence.

Illustrative estimates from published config geometry, not measurements
(decimal GB; the plan computes exact bytes from the checkpoint config):

| model | layers | per-layer bf16 | layers/stage | worst stage (weights) | peak incl. ~0.05 act + 2 reserve |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 36 | 0.386 | 4-5 | 2.79 | 4.84 |
| Llama-3.1-8B | 32 | 0.436 | 4 | 2.80 | 4.85 |
| Gemma-3-4B | 34 | 0.189 | 4-5 | 2.10 | 4.15 |
| a 14B dense model | ~40-48 | ~0.55 | 5-6 | 4.1-4.6 | 6.1-6.7 |

The Qwen3-8B row is computed from the public pinned config and the safetensors
headers: 36 layers, `hidden=4096`, `intermediate=12288`, 32 heads, 8 KV heads,
`head_dim=128`, vocab 151936. A layer is 192,946,432 parameters, the embedding
is 622,329,856, and the untied `lm_head` (another 622,329,856) is deleted and
not charged. Stage 0 therefore carries four layers plus the embedding:
`4 × 385,892,864 + 1,244,659,712 = 2,788,231,168` bytes. The other stages carry
at most five layers, `1,929,464,320` bytes; 36 layers over eight stages cannot
give every non-zero stage five. A 70B model would need about 17.5 GB per chip
at eight stages and is refused. That is a property of layer sharding, not of
the transport.

### 4.3 Stage model construction

`pipeline.build_stage` takes a `Weights` source (safetensors or a dict), the
config, a layer range, and a device:

1. **Meta init.** Build the causal-LM wrapper with
   `AutoModelForCausalLM.from_config(text_config, attn_implementation="eager",
   dtype=dtype)` inside `with torch.device("meta")`. No weight storage is
   allocated.
   For a multimodal Gemma 3 config (`model_type == "gemma3"`), build from
   `config.text_config` as a text-only `Gemma3ForCausalLM`; the vision tower is
   not built.
2. **Locate the base tower.** `base_model(wrapper)` accepts `wrapper.model`
   (Llama, Qwen, Gemma), `wrapper.gpt_neox` (Pythia) or `wrapper.transformer`;
   the module must expose `.layers`. Anything else is refused, not guessed.
3. **Keep the global layer list; replace non-local layers.** Gemma 2 and
   Gemma 3 choose the causal mask with `config.layer_types[i]`, where `i` is
   the index from `enumerate(self.layers)`. Slicing `base.layers` to
   `[lo:hi]` renumbers the first local layer to 0, so a full-attention layer
   receives the sliding mask (or the reverse). A probe with
   `T = 12 > sliding_window = 4` measured boundary differences of **4.30**
   (Gemma 3) and **4.91** (Gemma 2) under the slice design. Keep
   `base.layers` at full length and replace every layer outside `[lo, hi)`
   with a parameterless `SkipLayer` whose forward accepts the decoder-layer
   call signature (`hidden_states, *args, **kwargs`) and returns
   `hidden_states`. The native loop then keeps global indices and correct mask
   selection, while only the local layers hold weights. Save
   `real_layers = {i: base.layers[i] for i in range(lo, hi)}` before the
   replacement so the capture hooks reach the real modules. `SkipLayer`
   returns the hidden-state tensor, matching the transformers 5.x base-forward
   convention where the loop assigns the decoder-layer result directly. The
   pipeline requires transformers >= 5 and records the version; it refuses 4.x
   rather than guessing the older tuple convention.
4. **Neutralise the tail.** The final norm (`.norm`, `.final_layer_norm` or
   `.ln_f`, whichever exists) becomes `nn.Identity()`. The LM head is set to
   `None`. On stages with `lo > 0`, the embedding module
   (`.embed_tokens`, `.embed_in` or `.wte`) is set to `None`. The base forward
   only touches it when `inputs_embeds is None`.
5. **Rebuild the rotary module.** Read the rotary module the meta model built,
   then instantiate `type(rotary)(text_config)`. This is Hugging Face's own
   class and its own buffer computation, not a reimplementation. Gemma 3's
   per-type `full_attention_inv_freq` / `sliding_attention_inv_freq` buffers
   and linear factor are rebuilt exactly. The rebuilt module lands on the
   current default device; step 6 moves it with the rest of the stage.
6. **Materialise only local weights.** The wrapper's parameter names were
   captured before the layer replacement. For each local module (embedding on
   stage 0, then each real decoder layer), build a state dict keyed by the
   module's own names and call `module.load_state_dict(state, strict=False,
   assign=True)`. `assign=True` is required because the module is on `meta`;
   `copy_` into a meta parameter would fail. The weight source casts every
   tensor to the requested dtype before assignment. It resolves each
   text-model name through an explicit candidate list: the exact name first;
   then, for names under `model.`, the multimodal prefixes
   `model.language_model.` and `language_model.`; the GPT-NeoX name is already
   exact. An unresolved name is a hard error, never a skipped weight. After
   all assignments, call `stage.to(device)` once and assert that every
   parameter and buffer is on `device` and none is on `meta`. Loading
   device-resident tensors one at a time is an alternative, but the single
   move is the interface the CPU test can spy on and the XLA path is the
   standard `.to(xla)` transfer. A sharded checkpoint is resolved through
   `model.safetensors.index.json`; each requested tensor opens only its shard,
   and a single-file checkpoint is a one-shard case.
7. **Derived buffers.** `embed_scale` on Gemma 2/3 is a non-persistent buffer;
   materialise it from the module's own `scalar_embed_scale`, which is a Python
   float set at construction. The rotary buffers were rebuilt in step 5.
8. **Assertions.** Refuse if any parameter or buffer is still on `meta`; if
   exactly `hi - lo` real decoder layers are not present at the global indices
   `lo..hi-1`; if any tensor is not on `device`; if the actual parameter bytes
   exceed the planned stage bytes; or if
   `real_model.validate_config(stage_base)` does not report
   `config_matches_checkpoint is True`. The last check refuses a flat
   checkpoint whose live ladder is not the declared theta ladder (see §10).
   The same gate is added to `_expected_manifest`, so the single-process
   `extract_from_loaded` path gets it too, not only the pipeline.

The stage's `config` is the text config, so `real_model.validate_config`,
`find_rotary` and the existing capture adapters all run unchanged. Note that
`real_model.attention_modules(stage_base)` now returns **only the local**
attention modules, in global layer order. The capture code must address
`real_layers[global_layer]` and find its attention child; indexing
`attention_modules` with a global layer number would be off by `lo`.

`tpu_extract._expected_manifest` needs the same two corrections, because the
stage's live module list is partial and the flat ladder must come from the
checkpoint:

* `n_layers` becomes `config.num_hidden_layers`, not `len(attns)`. A stage with
  four local layers would otherwise advertise a four-layer model, and the merge
  would reject the ranks for disagreeing with each other and with the registry.
* for a flat model, `freqs` is read from the live `find_rotary(model).inv_freq`
  and tiled to `config.num_hidden_layers` rows. Rebuilding it from
  `inv_freq(rope_dim, theta)` hides a frequency-scaled checkpoint, which is
  exactly the Llama-3.1-8B case in §10. The config ladder remains the
  validation target, not the source of truth.

The rank's `expected` block therefore describes the **whole** model even though
the stage holds a slice of it. The pipeline also passes `config.num_hidden_layers`
to `_resolve_layers`; the stage's local module count is never used as the model
depth.

### 4.4 Stage execution

`pipeline.run_stage` is device-agnostic; the only XLA-specific call is
`xm.mark_step()` after the forward:

```python
def run_stage(stage, plan, prompt_rows, *, rank, out,
              layers, resume, device, is_xla) -> dict:
    ...
```

`layers` is the set of **global layer indices to capture**, not a model
depth. The pipeline always runs every decoder layer, because hidden states must
propagate from the embedding to the last layer; `--layers` only chooses which
Q/K chunks are written. A smoke run is therefore cheap only because the model
is small, not because it truncates the model.

For each prompt `p`:

1. **Resume check.** If the output boundary and every selected local chunk for
   `p` exist and hash-match, skip the forward. A missing boundary forces a
   recompute so downstream stages are not stranded; existing chunks are not
   rewritten.
2. **Input.** `prompt_rows[p]` carries the token ids the parent produced,
   already truncated to `max_tokens`, plus the text SHA-256. Stage 0 passes
   `input_ids` and `position_ids = arange(T)`. Later stages read
   `boundaries/after-layer-{lo-1:03d}/prompt-{p:02d}.npz`, verify its sidecar
   hash, assert its `n_tokens` equals `prompt_rows[p]["n_tokens"]`, and pass
   `inputs_embeds` plus the same explicit `position_ids`. Explicit positions on
   every stage keep the convention visible and identical.
3. **Forward.** `base(input_ids=..., inputs_embeds=..., position_ids=...,
   use_cache=False, return_dict=True)` inside `torch.no_grad()`. The native HF
   forward builds the causal/sliding masks, applies the embedding scale, and
   runs the decoder blocks; the non-local `SkipLayer` entries pass the hidden
   state through unchanged. We do not reimplement attention.
4. **Capture.** For each selected global layer in `[lo, hi)`, take the real
   decoder layer from `real_layers[global]`, find its attention child with
   `real_model._qkv_projector`, and register a pre-hook there. The projector
   applies QK-norm post-projection and pre-RoPE; for Qwen3 and Gemma 3 that is
   a **per-head RMSNorm**, not a scalar, and the projector applies it per head
   exactly as the model does. Hooks **store device tensors**; after the forward
   and `mark_step`, the stage moves them to CPU in one batch, expands GQA heads
   in numpy, and writes float32 chunks. This avoids a device sync inside every
   hook and keeps the captured frame identical to the existing extractor.
5. **Boundary.** Take `out.last_hidden_state` (all five families expose it;
   fall back to `out[0]` only if a future version renames it), cast to float32,
   and write `boundaries/after-layer-{hi-1:03d}/prompt-{p:02d}.npz` atomically
   with a JSON sidecar carrying its SHA-256, shape, source dtype and
   `n_tokens`. Because the later layers are skips, this is the hidden state
   after global layer `hi-1`, not after the last global layer.
6. **Rank manifest.** Append the chunk rows and boundary row to
   `pipeline/rank-{rank}.json` atomically after each prompt. The rank manifest
   carries the plan digest, the run key, the stage range, the `expected`
   geometry, dtype, backend, and chunks.

The final norm is never applied. The boundary after the last layer is the
pre-final-norm hidden state; Q/K capture never needs the normed state. The
final stage still writes its boundary for inspection, but nothing consumes it.

### 4.5 Boundaries

Boundary files are named by the **layer** they follow, not by stage, so a
different stage split can reuse them. They are small and atomic:

```
out/pipeline/boundaries/after-layer-003/prompt-00.npz
out/pipeline/boundaries/after-layer-003/prompt-00.json
```

The `.npz` holds `schema`, `values` (float32 `(1,T,H)`), `n_tokens`,
`hidden_size`, `after_layer`, `prompt`, and `source_dtype`. The sidecar holds
the path, SHA-256, shape and `n_tokens`. A consumer only accepts a boundary
whose sidecar exists and whose hash matches; a half-written `.npz` without its
sidecar is ignored. Float32 storage is lossless for a bfloat16 source and exact
for float32.

The sidecar is written **last**, after the `.npz` is atomically in place. A
consumer polls for the sidecar (0.2 s interval, bounded by
`--pipeline-timeout-s`), then verifies the hash. A sidecar that exists but
whose hash or `n_tokens` disagrees is an immediate error, not a retry: retrying
would hide a corrupted or foreign file. A missing sidecar at the timeout names
the producer rank, prompt and expected path.

There is no backpressure in v1. The campaign has eight prompts; the boundary
directory is bounded by `n_prompts × n_stages × (1 × T × H × 4)` and is about
0.5 GiB for the 8B case. A future prompt set large enough to matter can add a
consumed-marker window without changing the boundary format. Disk, not HBM, is
the next limit: a full Qwen3-8B extraction stores
`8 prompts × 36 layers × 2 × 32 heads × 512 tokens × 128 × 4` bytes of Q/K,
about 4.8 GB, on top of the 16 GB snapshot. The plan reports an estimate and
the runbook checks free space before starting.

### 4.6 Manifest merge

The parent reads every `pipeline/rank-*.json` whose `run_key` matches the
current plan and whose `expected` equals the plan's, a hard gate, unions their
chunks by `(prompt, layer)`, and verifies each chunk's hash against the file on
disk. The plan's `plan_sha256` is recorded in the merged manifest for
provenance, not used as a filter: the run key already pins geometry, prompt
digest and dtype, and the stage count and ranges are split-independent. A chunk
row whose file is missing
or whose hash does not match is dropped and the merged manifest is incomplete,
so a rerun can replace it. Two rank manifests that both claim the same key with
**different** hashes are a hard error, not last-writer-wins. The merged `manifest.json` keeps the
existing `rope_attribution/tpu_extract/v1` schema and fields, adds a
`sharding` block:

```json
{
  "mode": "pipeline",
  "n_stages": 8,
  "world_size": 8,
  "ranges": [[0, 4], [4, 8], [8, 12], [12, 16],
             [16, 20], [20, 24], [24, 28], [28, 32]],
  "plan_sha256": "...",
  "stage_bytes": [ 1, 2, 3, 4, 5, 6, 7, 8 ],
  "peak_bytes": [ 1, 2, 3, 4, 5, 6, 7, 8 ],
  "hbm_bytes": 16000000000,
  "reserve_bytes": 2000000000,
  "transport": "file-boundary",
  "boundary_root": "pipeline/boundaries"
}
```

and a `pipeline` block with the rank manifest paths, backend info and the
`torch_xla` version. `read_manifest` and `extracted_loaded` are unchanged; they
ignore the new blocks. `complete` is computed from chunks only, exactly as in
the single-process path.

The runner key is a SHA-256 of the canonical `expected` geometry, the
prompt-file digest and the dtype. A rank manifest with a different key is
ignored, so a stale rank manifest from a different prompt list, tokenisation or
ladder cannot contribute chunks. The merged manifest
is written atomically; the CLI returns 0 only when `complete is True`, and 2
otherwise, matching the existing incomplete-run contract.

### 4.7 Resume

A resume is valid for the same `expected` (model, revision, layers, heads,
head_dim, `max_tokens`, `qk_norm`, ladder), dtype and prompt-file digest,
exactly the existing `_RESUME_KEYS` plus `prompt_sha256`. The stage count and
ranges are **not** part of the key: a chunk at `(prompt, layer)` means the same
thing regardless of which stage produced it. A stage skips a prompt only when
both its output boundary and all selected local chunks are present; a missing
chunk recomputes the forward but does not rewrite the chunks that are present.

If a worker dies on a catchable exception, it writes
`pipeline/rank-{r}.error.json` with the exception type and message and exits
nonzero. Downstream workers see the error marker and raise immediately instead
of polling until the timeout. A hard kill (for example an OOM kill) cannot
write the marker; the timeout is the safety net for that case. The merge reports the
missing ranks and writes an incomplete manifest. `--pipeline-timeout-s`
defaults to 3600 per boundary; the timeout message names the stage, prompt and
expected path.

## 5. Data formats

| file | schema | contents |
|---|---|---|
| `out/pipeline/plan.json` | `rope_attribution/tpu_pipeline_plan/v1` | ranges, bytes, peaks, limits, dtype, revision, prompt digest, chunk-byte estimate, plan SHA-256 |
| `out/pipeline/prompts.json` | `rope_attribution/tpu_pipeline_prompts/v1` | index, text SHA-256, token ids, `n_tokens`, `max_tokens`, prompt digest |
| `out/pipeline/rank-<r>.json` | `rope_attribution/tpu_extract_rank/v1` | rank, range, run key, plan digest, expected geometry, chunks, boundaries |
| `out/pipeline/rank-<r>.error.json` | `rope_attribution/tpu_extract_error/v1` | rank, stage, exception, timestamp |
| `out/pipeline/boundaries/after-layer-XXX/prompt-XX.npz` | `rope_attribution/tpu_pipeline_boundary/v1` | float32 hidden states, prompt, layer, T, H, source dtype |
| `out/pipeline/boundaries/after-layer-XXX/prompt-XX.json` | same | SHA-256 and shape of the boundary |
| `out/manifest.json` | existing `rope_attribution/tpu_extract/v1` | merged chunks plus `sharding`/`pipeline` blocks |

Chunk files and their `rope_attribution/tpu_extract_chunk/v1` schema are
unchanged. A chunk produced by the pipeline is interchangeable with one
produced by the single-process extractor; §7.4 states the numeric tolerance.

## 6. CLI

`tpu_extract.py` gains:

```
--shard {none,fsdp,tp,pipeline}
--pipeline-stages N          # default: 8 on XLA, 1 on CPU
--pipeline-hbm-gb FLOAT      # default 16.0
--pipeline-reserve-gb FLOAT  # default 2.0
--pipeline-timeout-s INT     # default 3600
```

Rules:

* `--shard pipeline` ignores `--shard fsdp`'s `apply_sharding`; a call to
  `apply_sharding(..., "pipeline")` raises a clear `ValueError` because
  pipeline sharding is per layer, not per parameter.
* `--shard pipeline` refuses a `local:` model id with a message pointing at
  `own_model.load_own_checkpoint`; that checkpoint fits on one chip.
* `--shard pipeline --pipeline-stages 1` on CPU is the builder-equivalence
  path; on XLA it is the same as a single stage and is allowed for smoke tests.
* `--smoke` with pipeline captures two layers for one prompt and uses eight
  tokens. It still runs all decoder layers, because hidden states must reach
  every stage; `--pipeline-stages` may be any value from 1 to the number of
  layers. A two-stage TPU smoke is chosen to exercise one boundary, not
  because the smoke is limited to two layers.
* `--layers` keeps its existing meaning: a comma-separated list of global
  layers to capture. It never truncates the model or changes the plan.
* `--adapter` is validated but not used to choose the pipeline loader: the
  builder dispatches on the config, and a multimodal Gemma 3 config is reduced
  to its text tower. A value that disagrees with the config is refused rather
  than silently ignored.
* `--shard pipeline` runs `run_local` for `--device cpu` and the `xmp.spawn`
  launcher for `--device xla`; `auto` resolves as in the existing extractor.
  `cuda` is refused for the pipeline: there is no GPU stage launcher, and
  silently falling back to CPU would misdescribe the peak.
* The default remains `--shard none`; pipeline mode is explicit, so a TPU run
  never changes behaviour silently.

## 7. Correctness

### 7.1 Native forward, not a reimplementation

The stage runs Hugging Face's own base-model forward over the **full-length**
layer list, with non-local entries replaced by parameterless skips so the
global layer indices (and Gemma's per-layer mask selection) survive. Causal
masks, sliding masks, position ids, embedding scale, QK-norm order, partial
RoPE and fused QKV all come from the model code, not from this repository. The
only structural edits are: non-local layers become skips, Identity final norm,
no LM head, no embedding on later stages, and a rebuilt rotary module of the
same Hugging Face class.

### 7.2 Pre-RoPE frame

The capture hook runs on the attention module's input and applies
`_qkv_projector`, exactly as `extract_from_loaded` does. The stored tensor is
post-projection, post-QK-norm where present, pre-RoPE. Qwen3 and Gemma 3 use a
per-head RMSNorm (`q_norm`/`k_norm` with width `head_dim`), not a scalar;
`_qkv_projector` applies it per head, and the pipeline inherits that path
unchanged. The rotary rebuild affects downstream hidden states and therefore
downstream Q/K, so a wrong ladder is still detected by the end-to-end tests
even though each captured tensor is pre-RoPE.

### 7.3 Geometry cross-checks

Every stage computes the same `expected` geometry from its live modules and
config: global layer count from `config.num_hidden_layers`, head count, KV head
count, head dim, `qk_norm`, per-layer frequency ladder. A stage with local
layers uses the first local attention module for the head geometry; the merge
refuses if any two rank manifests disagree. `law_campaign.check_expected` runs
on the stage's live base when the model id is in `configs/models.json`; a
pre-registered geometry mismatch is a hard error before capture. The resolved
revision must also equal the registry's pinned revision for a registered
model; a different commit is refused even if the geometry happens to match,
because the weights are part of the pre-registration.

### 7.4 Numeric equivalence

The local feasibility probe (not a committed test) built two-stage models for
tiny Llama, Gemma 2, Gemma 3, Pythia and Qwen3 from `meta`, loaded a state
dict with `assign=True`, and compared to the full model. With a five-token
sequence:

* hidden state on the stage boundary: exactly equal (max abs difference 0.0)
  for all five families;
* Q/K of the first layer: exactly equal;
* Q/K of the second layer: max abs difference `3e-8` to `1.2e-6` in float32.

That short sequence does **not** exercise Gemma's sliding mask. A second probe
used `T = 12 > sliding_window = 4` and cut between a sliding and a
full-attention layer:

* slicing `base.layers` to the local range gave boundary differences of
  **4.30** (Gemma 3) and **4.91** (Gemma 2), because the local layer was
  renumbered to 0 and received the wrong mask;
* keeping the global layer list with `SkipLayer` placeholders gave
  **1.43e-6** (Gemma 3) and **9.54e-7** (Gemma 2).

The remaining difference is float32 rounding from splitting one graph into
two; the algorithm and the weights are the same. The committed tests therefore
use `T > sliding_window` for Gemma 2/3, cut across a layer-type boundary, and
assert `allclose` with a dtype-aware tolerance (float32: `atol=1e-6`,
`rtol=1e-5`; bfloat16: `atol=2e-3`, `rtol=1e-2`), not byte equality. A wrong
layer offset, a sliced layer list, a skipped QK-norm, a skipped embedding scale
or a mixed fused QKV split produces differences of order 1 and fails the same
test.

A one-stage pipeline run on CPU is compared to the existing
`extract_from_loaded` path; the Q/K tensors must agree to the float32
tolerance, and the test reports whether they are byte-identical. Both paths
run the same base forward and neither applies the final norm to the Q/K
capture, so byte equality is expected but is not the contract.

## 8. Tests and mutation verdicts

All tests are CPU-only. The XLA launch itself is `# pragma: no cover` and is
smoke-tested by the owner on the TPU, as the existing extractor already is.

| test | what it pins | mutation that must fail it |
|---|---|---|
| `test_plan_ranges_cover_every_layer_once` | contiguity, coverage, order | drop the last layer or overlap two ranges |
| `test_plan_balances_a_heavy_embedding` | dynamic programme vs. layer count | replace the DP with `n_layers // n_stages` |
| `test_plan_refuses_more_stages_than_layers` | no empty stage | remove the guard |
| `test_plan_refuses_a_stage_over_hbm` | fit gate and the named stage | remove the reserve or the `peak > hbm` comparison |
| `test_plan_excludes_the_lm_head` | stage 0 is not charged for a deleted head | include `lm_head` in the sum |
| `test_plan_refuses_an_unsupported_rope_type_before_download` | config-level rope gate | remove the rope-type check |
| `test_meta_model_keeps_every_parameter_on_meta` | meta init | build on CPU instead of `torch.device("meta")` |
| `test_stage_keeps_only_local_decoder_layers` | placeholder trim | leave a non-local real layer in place |
| `test_stage_preserves_gemma_global_mask_index` | §4.3 mask index; T > window | slice `base.layers` instead of using `SkipLayer` |
| `test_stage_moves_every_tensor_to_the_device` | one explicit `.to(device)` | skip the move |
| `test_stage_requests_no_remote_weight` | shard-local loading | load the full state dict |
| `test_stage_leaves_no_meta_tensor` | materialisation | skip one local layer |
| `test_stage_refuses_a_missing_weight` | no silent skip | use `strict=False` without a missing-key check |
| `test_stage_refuses_a_flat_ladder_mismatch` | §7.3 / §10 gate | accept `config_matches_checkpoint is False` |
| `test_prompts_are_tokenized_once_by_the_parent` | one tokenisation for every stage | retokenise in each stage |
| `test_pipeline_matches_full_llama` | layers, masks, GQA | wrong layer offset |
| `test_pipeline_matches_full_gemma2` | softcap, embed scale, sliding mask | skip `embed_scale` or slice the layer list |
| `test_pipeline_matches_full_gemma3` | dual ladders, QK-norm, sliding mask | rebuild rotary at the wrong theta or slice the layer list |
| `test_pipeline_matches_full_pythia` | fused QKV, partial RoPE | contiguous fused-QKV split |
| `test_pipeline_matches_full_qwen3` | per-head QK-norm | skip `q_norm`/`k_norm` |
| `test_one_stage_pipeline_equals_the_extractor` | stage builder vs. existing path | use a different forward path |
| `test_expected_manifest_counts_global_layers` | global depth from config, not local modules | use `len(attention_modules)` |
| `test_expected_manifest_reads_the_live_flat_ladder` | flat ladder from the checkpoint | rebuild it from `theta` |
| `test_boundary_round_trip_is_exact` | float32 boundary storage | store float16 or truncate |
| `test_boundary_tamper_is_refused` | sidecar hash | trust the path without the hash |
| `test_boundary_must_match_the_prompt_length` | stale/foreign boundary | accept any `n_tokens` |
| `test_resume_skips_a_finished_prompt` | resume | ignore the boundary/chunk check |
| `test_resume_does_not_rewrite_done_chunks` | write-once chunks | always call the writer |
| `test_merge_refuses_conflicting_hashes` | merge integrity | last-writer-wins |
| `test_merge_drops_a_missing_chunk` | availability vs. integrity | keep a row whose file is gone |
| `test_merge_is_incomplete_without_a_rank` | incomplete contract | mark complete from partial coverage |
| `test_pipeline_cli_exits_two_when_incomplete` | scheduler contract | return 0 |
| `test_safetensors_source_reads_only_requested_keys` | no full-model read | load every tensor in the file |

The device-move test uses a CPU spy on the single `.to(device)` call; the
actual XLA transfer is only proven by the owner's TPU smoke, which is why the
spec does not claim it as locally verified.

Each test's docstring will carry its mutation verdict in the repository's
existing style. The source-level mutations are verified by copying the target
file to `.tmp`, applying the mutation, running the single test, restoring the
file with `shutil.copyfile`, and comparing SHA-256, as in the previous card.

New tests are added to `tests/test_tpu_pipeline.py` except the safetensors
source test, which goes in `tests/test_tpu_extract.py` next to the existing
sharding tests. The existing suite count and the README's test count are
updated by the implementation card.

## 9. Runbook

### 9.1 CPU smoke (no TPU)

A two-stage smoke that captures the first two layers; all 12 layers still run:

```
python -m rope_attribution.tpu_extract \
  --model EleutherAI/pythia-160m \
  --revision 50f5173d932e8e61f858120bcb800b97af589f46 \
  --out .tmp/extract-pythia-smoke \
  --dtype float32 --device cpu --shard pipeline --pipeline-stages 2 \
  --smoke
```

Then a full 12-layer Pythia-160m run over four stages:

```
python -m rope_attribution.tpu_extract \
  --model EleutherAI/pythia-160m \
  --revision 50f5173d932e8e61f858120bcb800b97af589f46 \
  --out .tmp/extract-pythia-pipeline \
  --dtype float32 --device cpu --shard pipeline --pipeline-stages 4
```

Run the same full command on a separate output with `--shard none` and compare
the chunks layer by layer. The pipeline should match the existing path; the
only difference allowed is float32 graph-splitting noise, which the test
bounds.

### 9.2 TPU smoke (owner-run)

```
python -m rope_attribution.tpu_extract \
  --model EleutherAI/pythia-160m \
  --revision 50f5173d932e8e61f858120bcb800b97af589f46 \
  --out /tmp/extract-pythia-pipeline \
  --dtype bfloat16 --device xla --shard pipeline --pipeline-stages 2 \
  --smoke
```

The smoke still runs all 12 layers; two stages are chosen to exercise one
boundary round-trip, not because the model is truncated. This proves the
launcher, the boundary, the rank merge and the exit code on the real image
before any 8B download. The full 12-layer Pythia-160m run with eight stages is
the next smoke; it exercises every stage range.

### 9.3 Qwen3-8B

```
python -m rope_attribution.tpu_extract \
  --model Qwen/Qwen3-8B-Base \
  --revision 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 \
  --out /tmp/extract-qwen3-8b \
  --dtype bfloat16 --device xla --shard pipeline --pipeline-stages 8
```

The plan must print a per-stage peak below 16 GB before the download. Then the
campaign measures the extracted manifest with
`adapter: "extracted"`.

### 9.4 Later rows

Gemma 2 2B and Llama 3.1 8B after the licenses; the own 303M after training;
Gemma 3 4B after access; 14B only after the 8B pipeline is validated on the
real slice. The order is the one already agreed:
Pythia-410M → Qwen3-8B → Gemma-2-2B → Llama-3.1-8B → own 303M → Gemma-3-4B →
14B.

## 10. Honesty boundary and open blockers

* **No XLA run is possible locally.** The plan arithmetic, the stage builder,
  the boundary round-trip and the merge are tested on CPU; the XLA allocator's
  actual peak is not. The parent's pre-download gate uses the configured limit;
  each worker re-checks `xm.get_memory_info()["bytes_limit"]` after
  `xm.xla_device()` and refuses a stage that does not fit. The actual allocator
  peak is logged, not used as a hard gate. The owner's TPU smoke is the first
  real evidence.
* **The Gemma mask-index bug was found in review, not on the TPU.** Slicing
  `base.layers` renumbers layers and gives Gemma 2/3 the wrong mask; the
  `SkipLayer` design is the fix, and the long-sequence probe above is the
  evidence. This is exactly the class of finite, plausible, wrong result the
  project refuses, so the design keeps the global list even though it costs a
  no-op module per non-local layer.
* **Llama-3.1-8B's `llama3` rope scaling is not the flat theta ladder.** The
  existing `validate_config` compares the checkpoint's live `inv_freq` with
  `inv_freq(rope_dim, theta)` and returns `config_matches_checkpoint = False`
  for a frequency-scaled ladder. The real protection in this spec is the
  pre-download gate that refuses a flat `rope_type` other than `default`, so
  the 16 GB download never starts; the single-process extractor separately
  reads the live ladder and refuses a disagreement. The stage builder rebuilds
  the rotary ladder from the config before loading weights, so its own
  `config_matches_checkpoint is True` check is builder consistency, **not**
  detection of a checkpoint whose non-persistent live buffer disagrees with
  its config. Llama-3.1-8B is therefore blocked by the adapter, not by
  sharding, until a fixed-ladder (`llama3`/YaRN) adapter is written and tested.
  This is a separate card; it must not be hidden inside the sharding change. A
  flat `linear` model is blocked by the same conservatism because the flat
  adapter has no scaling term; the per-layer `linear` path used by Gemma 3 is
  supported.
* **Gated checkpoints.** Gemma 2 2B, Llama 3.1 8B and Gemma 3 4B still need the
  licence accepted on each model page; a token alone is not enough. The
  pipeline is ready but the run is blocked.
* **Own 303M.** The loader exists; the checkpoint does not. Pipeline sharding
  is not used for it.
* **`transformers` version.** The `SkipLayer` placeholder matches the
  transformers 5.x base-forward convention (the decoder layer returns the
  hidden state, not a tuple). The pipeline requires transformers >= 5, records
  the exact version in the manifest, and refuses 4.x before loading weights.
  The existing single-process extractor keeps its wider `>=4.40` support; this
  is a pipeline-only constraint.
* **`torch_xla` version.** The launcher follows `tpu_launch.py`'s `xmp.spawn`.
  If the TPU image has moved to `torch_xla.launch` and removed `xmp`, the
  launcher needs the same small change as the trainer; the worker code is
  unaffected. The spec records the version in the manifest so a run is
  reproducible.
* **No training.** This is inference only: `model.eval()`,
  `requires_grad_(False)`, `torch.no_grad()`. No optimizer, no backward, no
  `train.py` import.

## 11. Implementation order (high level)

1. `pipeline.py`: pure `StagePlan`, `plan_stages`, `plan_from_model`,
   `build_plan`/fit gate, and the config-level rope-type gate. Tests first
   (ranges, balance, fit, lm-head exclusion, meta bytes, rope refusal).
2. `pipeline.py`: `Weights` protocol, `DictWeights`, `SafetensorsWeights`,
   `base_model`/`embedding`/`final_norm` adapters, `SkipLayer`, `build_stage`.
   Tests first (local-only, no meta, device move, missing weight, Gemma mask
   index, registry geometry).
3. `pipeline.py`: `prompts.json`, `run_stage`, boundary read/write, rank
   manifest, error marker, merge. Tests first (round-trip, tamper, resume,
   merge, tokenise-once).
4. `tpu_extract.py`: CLI flags, `extract_pipeline`, XLA parent/worker and
   `xmp.spawn`, one-stage equivalence, the `_expected_manifest` global-depth
   and live-ladder fixes, docs. Tests first (CLI exit codes, one-stage
   equality, manifest geometry).
5. Docs: `docs/LAW_CAMPAIGN.md` §11, `README.md`, `real_model_requirements.txt`
   note; no paper changes (no new paper number).
6. Owner-run CPU 160M smoke, then TPU 160M smoke, then Qwen3-8B.

The implementation plan is written after this spec is approved; it will split
these into disjoint-file tasks with a gate after each.
