# The window-law campaign: pre-registration

**Status boundary.** This document fixes the hypotheses, the checkpoint set, the
texts, the windows and the decision rules *before* the campaign is run on the
new checkpoints. The three canonical rows already exist in
`results/collapse.json` and `results/usefulness.json`; the campaign re-measures
them under one provenance block, so a disagreement is a finding about the
runner, not a licence to pick the older number. The baseline re-measurement is
recorded in Section 10, together with the first scale point (410M); the 2B, 4B
and 8B rows are still future work. No number below is a new result, and nothing
here enters `paper/main.tex` until the corresponding artifact is committed.

## 1. The question

The paper's law is about one rotary pair: over a window of width `L`, a
position-free constant cannot track `c(d) = rho cos(theta d - psi)` better than
relative error `1` once `x = theta L >= 2 pi`, and below the threshold the
attainable error is the exact band `[(1 - cos(x/2))/2, sin(min(x, pi)/2)]`. The
campaign asks four things at once:

- **H1 (law).** On every checkpoint and every rotary pair, the measured
  channel-level minimax error is `1` for `x >= 2 pi` and stays inside the band
  for `x < 2 pi`.
- **H2 (rate).** The equal-weight per-pair sign-flip rate on the 13-point log
  grid `(1, 2, 4, ..., 4096)` reproduces the committed baseline, and the
  uniform-grid rate stays higher by the amount the grid change predicts. The
  rate is a functional of the grid; the law is not.
- **H3 (QK-norm).** A per-head positive norm applied after projection and
  before RoPE folds into `rho` and leaves `psi` and the law unchanged. The
  campaign's test is that a QK-norm checkpoint satisfies H1 and H5 with the
  capture taken at the tensor the model actually rotates; the folding itself is
  algebra, and the adapter's order is pinned separately in
  `tests/test_real_model.py`.
- **H4 (scale).** Moving from 135M--160M to 410M, 2B, 4B and 8B changes which
  fraction of pairs is past the threshold and the rotary fraction of the score;
  it does not change the channel-level law at a given `x`.
- **H5 (softmax).** The log-odds identity, the odds factorisation, the
  closed-form contrast and the centred gradient are exact to the dtype floor;
  the contrast is blind at separation `2 pi / theta`, so the softmax introduces
  no second length scale.

## 2. Checkpoints

`configs/models.json` is the pre-registration. Every revision is a 40-hex Hub
commit (or the sentinel `local`), and the runner refuses a loaded config whose
geometry disagrees with its `expected` block.

| model | params | role | adapter | status | why |
| --- | ---: | --- | --- | --- | --- |
| `EleutherAI/pythia-160m` | 160M | baseline | flat | baseline | partial RoPE (25%), the dilution reference |
| `JackFram/llama-160m` | 160M | baseline | flat | baseline | full RoPE, no GQA |
| `HuggingFaceTB/SmolLM-135M` | 135M | baseline | flat | baseline | full RoPE with 3 KV groups |
| `EleutherAI/pythia-410m-deduped` | 410M | scale-cheap | flat | baseline | cheapest scale point with a public SAE; partial RoPE (25%), measured in §10 |
| `Qwen/Qwen3-8B-Base` | 8.0B | QK-norm scale | flat | planned | ungated, 32 query / 8 KV heads, QK-norm, theta 1e6 |
| `google/gemma-2-2b` | 2.0B | Gemma Scope | flat | blocked-gated | license not accepted; softcap 50, no QK-norm |
| `google/gemma-3-4b-pt` | 4.0B | QK-norm scale | gemma3 | blocked-gated | nested text tower, dual RoPE, sliding 1024; adapter ready, license manual |
| `meta-llama/Llama-3.1-8B` | 8.0B | scale | flat | blocked-gated | license not accepted; no QK-norm, theta 500k |
| `local:train_303m` | 303M | own model | own | blocked-checkpoint | loader ready; checkpoint comes from the TPU run |

`planned` entries are not run by a default invocation. They are promoted to
`baseline` only after their first successful campaign artifact, so a default
run cannot pull a gated 8B checkpoint or an adapter that does not exist. A
`blocked-*` entry is skipped unless its id is passed explicitly; passing it is
a request to test the blocker, not a promise that it runs.

The 8B rows need either TPU extraction or sharded bf16. Local float32 loading
is not an option: 8B float32 is about 32 GB against roughly 14 GB free.
`tpu_extract.py` implements the extraction path and a 1D FSDP shard; its XLA
branch has not yet run on a real TPU, so the 8B rows stay `blocked` until it
does. `--shard tp` is refused by design: tensor parallelism needs a different
placement per projection, and guessing it would produce wrong numbers rather
than a slow run.

## 3. Texts, tokens and seeds

- Prompts: `rope_attribution.real_model.DEFAULT_PROMPTS`, the same tuple the
  committed baselines used. The artifact stores `sha256` of every text, not a
  paraphrase of it.
- Seed: `20260906` for every measurement. The seed controls tokenisation and
  sampling, not a stochastic estimator; the per-pair measurement is
  deterministic given the prompt.
- Tokens: `max_tokens = 512` for collapse and usefulness. The softmax identity
  check uses `min(max_tokens, 128)` and the first prompt, because exactness is
  per head and does not need a second text; the artifact records both limits.
- Distances: the 13-point log grid `(1, 2, 4, 8, 16, 32, 64, 128, 256, 512,
  1024, 2048, 4096)`. This is the grid behind the canonical `27.0%`; it is
  fixed, not chosen after seeing a rate.
- Windows: `(8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)`. The smallest
  window is 8 because a window must contain at least one distance and the
  collapse measurement needs several; the canonical per-pair rate uses the
  distance grid above, not this list.

## 4. Metrics, exactly

For one pair `k` and one window `L`:

- `channel_rel_minimax`: the minimax relative error of the best constant,
  `max_d |c(d) - midrange| / rho`, computed in closed form from the phase the
  window sweeps. The law predicts `1` at `theta L >= 2 pi`.
- `channel_rel_mean`: the relative error of the window mean, the surrogate a
  practitioner would actually use. It is reported beside the minimax value so
  the difference between "best constant" and "mean constant" is visible.
- `score_rel`: the same error after summing the pairs and the unrotated tail,
  normalised by the score. This is the diluted quantity, not the law.
- `past_threshold_fraction`: the fraction of measured pairs with
  `theta L >= 2 pi`.
- `sign_flip_fraction_pooled`: over all pairs and distances in the grid, the
  fraction where the sign of the constant surrogate differs from the sign of
  the exact contribution. Equal weight per pair, then pooled; the head-pooled
  and per-model variants are recorded separately.
- `rel_err_median`: the median relative error of the mean surrogate on the
  grid. This is the `1.13` baseline, a different functional from the sign-flip
  rate and from the minimax law.
- Softmax rows: `log_odds_residual_max`, `odds_residual_max`,
  `contrast_residual_max`, `blind_at_period_residual_max`,
  `centered_gradient_residual_max`, plus descriptive pair shares. The first
  four are algebraic identities and must sit at the float64 floor; the centred
  gradient is a finite-difference check with `eps = 1e-6`, so its floor is
  `O(eps)` rather than `1e-15`.

## 5. Decision rules

Fixed before the run:

1. **H1 passes** if, for every measured pair with `x >= 2 pi`, the channel
   minimax error is `1` within `1e-6`, and every pair with `x < 2 pi` lies
   inside the band within `1e-6`. A single violation is a failure of the law on
   that checkpoint and is reported with the layer, head, pair and window.
2. **H2 replicates** if the pooled sign-flip rate is `27.0 +/- 1.0` points and
   the per-model rates preserve the baseline ordering (Pythia above the two
   full-RoPE models). The uniform-grid rate is not re-measured here; the
   committed `results/usefulness_grid_independence.json` covers that functional,
   and a disagreement between the two artifacts is a finding about the grid,
   not evidence for a new law.
3. **H3 passes** if the QK-norm checkpoint satisfies H1 and H5. That is the
   campaign-level evidence; the folding itself is algebra, and the capture
   order (after projection, before RoPE) is pinned by
   `tests/test_real_model.py`. A failure of H1 or H5 is an adapter finding, not
   evidence against the folding.
4. **H4 passes** if H1 passes on every scale checkpoint and the measured
   channel-level error, plotted against `x`, lies on the same band at every
   scale. The informative scale-dependent quantities are
   `past_threshold_fraction` and the rotary fraction; a scale-dependent
   channel law is a finding that would narrow the paper's claim.
5. **H5 passes** if the log-odds, odds, contrast and blindness residuals are at
   most `1e-9`, and the centred gradient is at most `1e-4`. These ceilings are
   deliberately above the measured float64 floors, so a dtype or hardware
   change does not turn a correct implementation red.

A failed hypothesis is not repaired by changing the grid, the seed, the prompt
or the tolerance. It is recorded, and the paper's claim is narrowed.

## 6. Artifacts and provenance

One command produces the campaign artifact:

```
python -m rope_attribution.law_campaign --out results/law_campaign.json
```

Each model row contains the registry checks, the resolved Hub revision, the
git commit and dirty flag, Python/torch/transformers/numpy versions, the host,
and the SHA-256 of every prompt. A row with `status: error` is data: the
campaign continues, and the process exits nonzero so a partial file cannot be
mistaken for a complete one. The detailed per-head softmax rows live in
`results/softmax_decomposition.json`; the campaign embeds the full softmax
payload in each model row, so the paper can cite one provenance block.

Re-running after a code change is expected to reproduce the numbers; the
artifact records the commit, so a difference is attributable. A dirty working
tree is recorded as `dirty: true` and is not a release artifact.

## 7. Failure modes the campaign must distinguish

- **Gated, not broken.** A 401 is a license step, recorded as
  `blocked-gated`, not an architecture failure.
- **OOM, not a null result.** An 8B checkpoint that does not fit is a hardware
  limit; it must not be reported as "the law does not hold at 8B".
- **Adapter, not a law violation.** A nested text tower or a dual RoPE base is
  a code gap. The flat adapter refuses it by design; a wrong measurement is
  worse than no measurement.
- **Revision drift.** A Hub commit that no longer resolves to the pinned
  snapshot is refused before measurement. `revision_requested` and
  `revision_resolved` are both recorded.
- **float32 saturation.** Pythia logits saturate float32; the exact softmax
  reconstruction already shows a `9.5e-3` residual there against `2.7e-6` on
  the other two. This is a dtype effect, and the identity ceilings above are
  set to survive it without hiding an algebra error.
- **Partial RoPE and GQA.** Pythia rotates 25% of each head; SmolLM replicates
  each KV head three times. The runner measures one replica per group and
  reports the rotary fraction, so neither is silently counted as a full-RoPE
  head.

## 8. What the campaign does not claim

It does not train a model, evaluate a downstream task, or measure an attention
output against a task metric. It does not establish that a particular
attribution method improves a particular benchmark. It characterizes the
score-level object and the exact softmax identities; the downstream protocol
is separate and remains a pre-registration until it produces its own artifact.

## 9. Change control

The `campaign` block in `configs/models.json` (seed, windows, distance grid,
max tokens, prompt source) is frozen at the values above. Changing any field is
a new campaign version, not an edit, and requires a new artifact path. Adding a
checkpoint is allowed without a version bump only if its `expected` geometry is
complete and its status is `planned` or `blocked-*`; promoting it to `baseline`
is a decision recorded with the artifact that measured it.

## 10. First run: the four baselines

The four rows were measured at commit `8be8983` with a clean working tree; the
artifact is `results/law_campaign.json`. All four revisions resolved to their
registry pins, every geometry check passed, and the run took one process per
checkpoint. The 410M row was requested explicitly while its registry status was
still `planned`; promoting it to `baseline` is the decision this artifact
records, as §9 requires. The campaign block now also records `dtype` and
`device`; the frozen fields of §9 are unchanged.

- **H1 passed on all 58 bins.** Every bin with `x >= 2 pi` reports the minimax
  error exactly `1` (median and minimum), and every sub-threshold bin lies
  inside the band. The past-threshold fractions are `0.750`, `0.719`, `0.719`,
  `0.750`.
- **H2 passed.** The pooled sign-flip rate over the three canonical checkpoints is
  `27.040%`, against the committed `27.042%`: a difference of `0.002` points.
  Per model the campaign gives `28.416%` (Pythia-160M), `26.292%` (Llama),
  `26.413%` (SmolLM) and `27.847%` (Pythia-410M); the pre-registered ordering
  holds, with both partial-RoPE checkpoints above both full-RoPE ones.
- **H4 opened.** The 410M row is the first scale point. Its past-threshold
  fraction is `0.750`, identical to the 160M Pythia row, because both rotate the
  same quarter of each head at the same base: scale alone does not move which
  pairs are past `2 pi`. The rate moves by `0.57` points from 160M to 410M, and
  the channel-level minimax error is still exactly `1` past the threshold. That
  is the law's scale-invariance at the resolution this campaign can test; the
  2B, 4B and 8B rows remain future work.
- **H5 passed.** The largest log-odds residual is `8.3e-11`, the contrast and
  blindness residuals are `1.1e-13` and `1.2e-13`, and the centred gradient is
  `5.3e-6`, all below the pre-registered ceilings.

The three canonical rows reproduce the previous campaign artifact bit for bit:
same headline values, the same `44` bins, the same usefulness payload and the
same softmax floors. The 410M row is new, and the total is now `58` bins.
Against `results/collapse.json` the rate and the score-level median still differ
in the fourth decimal (Pythia's score error is `0.0516` here against `0.0522` in
that artifact); the law-level quantities are exact, and the residual is
consistent with a float32 BLAS reduction order between the hosts that produced
the two artifacts. The paper keeps the committed canonical values; this
artifact is a replication, not a replacement. Bit equality with `collapse.json`
would require pinning the BLAS and the thread count, which the artifact does
not do.

## 11. Pre-campaign tooling

Five pieces make the next rows a data-entry exercise rather than a new
measurement program.

- **`law_campaign.py`** is the single runner. It validates the registry, checks
  the loaded geometry against `expected`, loads each checkpoint once, records
  provenance, and writes strict JSON. `--plan` answers "what would run" without
  downloading; `--resume` keeps successful rows and retries only the rest; the
  memory guard refuses a load that would not fit.
- **`tpu_extract.py`** captures pre-RoPE Q/K vectors layer by layer, with a
  SHA-256 per chunk, prompt hashes in the manifest, layer-level resume, and the
  per-layer frequency ladders. The extracted manifest is a first-class campaign
  adapter (`adapter: "extracted"`), so a TPU run and a live checkpoint produce
  the same measurement shape. `--smoke` captures two layers and eight tokens
  from one prompt, which is the cheapest way to prove the XLA path before a
  multi-hour extraction; a partial run exits `2` and prints `complete=False`, so
  a scheduler cannot mistake resumable chunks for a finished manifest. The
  resume key covers the token budget and the ladder as well as the checkpoint,
  because reusing an eight-token smoke chunk in a 512-token run would describe a
  different experiment.
- **`own_model.py`** loads a `train.py` checkpoint and exposes the trainer's
  `capture["pre_rope"]` tensors through the same `HeadVectors` interface. The
  model is not a Hugging Face checkpoint; the loader is the only new adapter.
- **`gemma3.py`** extracts the text tower of a Gemma 3 checkpoint, keeps the
  per-type ladders (10k sliding, 1M full with linear scaling 8), and captures
  after the model's own QK-norm and before RoPE. Gemma 3 is measurable; the
  remaining blocker is the manual license.
- **`configs/prompts.json`** pins the SHA-256 of every prompt and long text, so
  a text edit is a new campaign version rather than a silent change. The
  registry and the prompt manifest are checked by the test suite.

### Pipeline sharding

`tpu_extract.py --shard pipeline` keeps one contiguous range of decoder layers
on each process, so a TPU v5e-8 run holds each layer once across the eight
chips instead of reloading the whole model per shard. The order is fixed: the
config and the tokenizer are read first, `pipeline/prompts.json` and
`pipeline/plan.json` are written, and only then is the snapshot downloaded. The
plan records the resolved commit, the per-stage `stage_bytes` and `peak_bytes`,
and `enforce_fit` refuses a stage over the per-chip HBM limit before any weight
exists on disk. Eight stages is the XLA default; `--pipeline-stages` may be any
value from 1 to the number of layers, and the CPU path runs all stages in rank
order in one process.

Each rank writes `pipeline/rank-{r}.json` and the hidden-state boundary under
`pipeline/boundaries/after-layer-{i:03d}/prompt-{p:02d}.npz` with a JSON
sidecar carrying `n_tokens`, shape, source dtype and SHA-256. The boundary is
float32 regardless of the compute dtype, so the transport is lossless for
bfloat16 and float32 alike. `run_stage` checks the range, the expected geometry,
the run key and the plan digest before any forward. A finished prompt resumes
only when its boundary and every selected chunk still hash-match; a failure
leaves `pipeline/rank-{r}.error.json`, and a downstream rank raises on that
marker instead of polling to the timeout. The merge unions rank chunks by
`(prompt, layer)` and writes the existing `rope_attribution/tpu_extract/v1`
manifest with a `sharding` block. `plan_sha256` is provenance, not a merge
filter: the run key already pins geometry, prompt digest and dtype, and the
stage count and ranges are split-independent.

The pipeline needs `transformers >= 5` because `SkipLayer` matches the 5.x
decoder-layer convention; the single-process extractor keeps its wider floor.
The owner-run order is CPU Pythia-160M (two stages, `--smoke`), TPU Pythia-160M
(two stages, then eight, no `--smoke`), Qwen3-8B-Base (eight stages), and only
then the gated rows. A stage that does not fit is reported with its number, the
planned `peak_bytes` and the live `xm.get_memory_info()`; the stage count is
never silently reduced.

Two honesty limits belong here rather than in a success claim. The parent's
pre-download gate uses the configured HBM limit, and each worker re-checks the
live limit after `xm.xla_device()`; the actual allocator peak is logged, not
used as a hard gate, until the owner's TPU smoke exists. The stage-level rotary
check rebuilds the ladder from the config, so it is a builder-consistency check,
not a detector of a checkpoint whose non-persistent live buffer disagrees with
its config. The real protections are the pre-download flat rope-type gate and
the single-process live-ladder read. Llama-3.1-8B is blocked by its flat
`llama3` rope type, not by sharding; the own 303M is out of scope for the
pipeline because its loader is single-process and the checkpoint does not exist.

The drift gate is separate from the per-push CI. `scripts/check_campaign_drift.py`
compares a fresh artifact with the committed one on the campaign block, the
model set, the head counts and nine headline numbers, with a tolerance far below
the pre-registered decision bands. `.github/workflows/campaign-drift.yml` runs
that comparison weekly and on demand; a red job means the code or a pinned
checkpoint moved under a published number, not that the artifact should be
regenerated to make it green.
