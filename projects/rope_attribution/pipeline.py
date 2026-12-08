"""Plan contiguous layer stages for layer-pipelined inference.

What this is
------------
A layer-pipelined run keeps one contiguous block of decoder layers on each
worker.  This module answers two questions before any weight is downloaded:
where to cut the layer list, and whether the resulting stage fits in HBM.

``plan_stages`` solves the cut exactly.  ``cost[i][s]`` is the smallest
possible maximum stage weight for layers ``i..n-1`` split into ``s`` non-empty
contiguous stages, with the embedding charged to the stage that starts at
layer 0.  The table is filled over suffixes and the cut is reconstructed
forward, choosing the **smallest** ``j`` that preserves the optimum.  That
tie-break is deliberate: a heavy embedding makes stage 0's first layer
expensive, and the smallest-``j`` rule moves the following layers off stage 0
instead of piling them onto it.

``enforce_fit`` is the gate the caller runs after planning.  It raises
``MemoryError`` for the first stage whose peak (weights + activations +
reserve) exceeds the HBM limit, and names the stage, its peak, the limit, the
reserve and, when the plan records them, the stage's largest tensors.

This is an estimate, not a measurement: activations are one number supplied by
the caller and allocator fragmentation is not modelled.  The live worker
re-check is the backstop.

``plan_from_model`` builds the same :class:`StagePlan` from a meta model, before
any weight is downloaded: it sums each decoder layer, charges the embedding to
stage 0 and excludes the LM head and the final norm, which the forward deletes.
``check_rope_type`` refuses a non-pure rotation before that download.
A multimodal wrapper (Gemma 3's ``Gemma3Config``) is unwrapped to its
``text_config`` before any of those reads, so the wrapper shape and the text
shape follow one path and cannot disagree.
``expected_geometry`` rebuilds the rotary ladder from the config with the same
class ``build_stage`` uses, so the plan's ``freqs_by_layer`` is bit-identical to
the stage's.  ``plan_payload``/``write_plan``/``read_plan`` serialise the plan as
canonical JSON with a SHA-256 over everything but the digest itself.

``prompt_payload`` tokenises every text exactly once in the parent and records
the ids behind a digest, so a stage cannot tokenise the same prompt differently.
``write_boundary``/``read_boundary`` carry the hidden state between stages as
float32 ``(1, T, H)`` files named by the layer they follow; the sidecar is
written last and checked before the file is trusted, and a poll that times out
names the producer rank, prompt and layer directory.

``build_stage`` materialises exactly one contiguous stage.  It builds the family
wrapper on ``meta`` so no checkpoint tensor is allocated, keeps the full decoder
layer list (replacing remote layers with a pass-through) so families that key
their attention mask by the global layer index keep working, rebuilds the rotary
ladder from the config, and loads only the stage's own tensors.
``DictWeights`` and ``SafetensorsWeights`` are the two sources;
``resolve_weight`` maps a wrapper name through the multimodal prefixes and never
skips a missing one.

``run_stage`` executes one assigned slice.  It checks the plan's range,
geometry, run key and digest before any forward, captures only the requested
local layers, and resumes a prompt only when its boundary and every selected
chunk are still hash-valid.  Chunks from any rank with the same run key can be
reused, so a different split does not redo finished work.  A failure leaves a
rank error marker for the next stage instead of a silent timeout.

``merge_manifests`` folds the rank manifests into the extractor's manifest.
It keeps only ranks with the plan's run key and expected geometry, records the
plan digest without filtering on it, refuses conflicting hash claims, drops
rows whose file is gone or damaged, and computes completion from the surviving
chunks.  The extra ``sharding`` and ``pipeline`` blocks are ignored by the
existing readers, so ``read_manifest`` and ``extracted_loaded`` stay unchanged.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from torch import nn

from rope_attribution import real_model as RM
from rope_attribution import tpu_extract as TX

_INFEASIBLE = float("inf")

_EMBEDDING_ATTRS = ("embed_tokens", "embed_in", "wte")
_FINAL_NORM_ATTRS = ("norm", "final_layer_norm", "ln_f")
_PLAN_SCHEMA = "rope_attribution/tpu_pipeline_plan/v1"
_PROMPTS_SCHEMA = "rope_attribution/tpu_pipeline_prompts/v1"
_BOUNDARY_SCHEMA = "rope_attribution/tpu_pipeline_boundary/v1"
_RANK_SCHEMA = "rope_attribution/tpu_extract_rank/v1"
_RANK_ERROR_SCHEMA = "rope_attribution/tpu_extract_error/v1"
_BOUNDARY_POLL_S = 0.2


@dataclass(frozen=True)
class StagePlan:
    """A contiguous split of the decoder layers and its memory arithmetic.

    ``ranges[r] == (lo, hi)`` is the half-open layer interval owned by stage
    ``r``.  ``stage_bytes`` is the weight footprint of that interval, with the
    embedding charged to the stage that starts at layer 0.  ``peak_bytes``
    adds ``activation_bytes`` and ``reserve_bytes`` to each stage, and ``fits``
    is whether every peak is at most ``hbm_bytes``.

    ``largest`` optionally records, per stage, the biggest tensors as
    ``(name, bytes)`` pairs.  It defaults to empty, meaning "not recorded";
    ``enforce_fit`` includes it in the error only when it is present.
    """

    ranges: tuple[tuple[int, int], ...]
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
) -> StagePlan:
    """Split ``layer_bytes`` into ``n_stages`` contiguous, non-empty stages.

    The split minimises the largest stage weight (embedding included on the
    stage that starts at layer 0), then reconstructs forward with the smallest
    cut that keeps that optimum.  Byte counts must be non-negative and there
    must be at least one layer and no more stages than layers.
    """
    sizes = list(layer_bytes)
    n_layers = len(sizes)
    if n_layers < 1:
        raise ValueError("need at least one layer to plan")
    if n_stages < 1:
        raise ValueError("need at least one stage")
    if n_stages > n_layers:
        raise ValueError(
            f"cannot split {n_layers} layers into {n_stages} stages: "
            "more stages than layers"
        )
    for name, value in (
        ("embed_bytes", embed_bytes),
        ("activation_bytes", activation_bytes),
        ("reserve_bytes", reserve_bytes),
        ("hbm_bytes", hbm_bytes),
    ):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    if any(size < 0 for size in sizes):
        raise ValueError("layer_bytes must be non-negative")

    # suffix[i] is the weight of layers i..n-1.
    suffix = [0] * (n_layers + 1)
    for i in range(n_layers - 1, -1, -1):
        suffix[i] = suffix[i + 1] + sizes[i]

    # cost[s][i]: best possible largest stage weight for layers i..n-1 in s
    # stages.  Only i <= n_layers - s is feasible.
    cost: list[list[float]] = [
        [_INFEASIBLE] * (n_layers + 1) for _ in range(n_stages + 1)
    ]
    cost[0][n_layers] = 0
    for s in range(1, n_stages + 1):
        for i in range(n_layers - s + 1):
            best = _INFEASIBLE
            for j in range(i + 1, n_layers - s + 2):
                weight = suffix[i] - suffix[j]
                if i == 0:
                    weight += embed_bytes
                best = min(best, max(weight, cost[s - 1][j]))
            cost[s][i] = best

    # Reconstruct forward, taking the smallest cut that keeps the optimum.
    ranges: list[tuple[int, int]] = []
    i = 0
    for s in range(n_stages, 0, -1):
        cut = next(
            j
            for j in range(i + 1, n_layers - s + 2)
            if max(
                suffix[i] - suffix[j] + (embed_bytes if i == 0 else 0),
                cost[s - 1][j],
            )
            == cost[s][i]
        )
        ranges.append((i, cut))
        i = cut

    stage_bytes = tuple(
        suffix[lo] - suffix[hi] + (embed_bytes if lo == 0 else 0)
        for lo, hi in ranges
    )
    peak_bytes = tuple(
        size + activation_bytes + reserve_bytes for size in stage_bytes
    )
    return StagePlan(
        ranges=tuple(ranges),
        stage_bytes=stage_bytes,
        peak_bytes=peak_bytes,
        activation_bytes=activation_bytes,
        reserve_bytes=reserve_bytes,
        hbm_bytes=hbm_bytes,
        fits=all(peak <= hbm_bytes for peak in peak_bytes),
    )


def enforce_fit(plan: StagePlan) -> None:
    """Raise ``MemoryError`` for the first stage whose peak exceeds HBM.

    A plan whose every peak fits is a no-op.  Otherwise the message names the
    first failing stage, its peak, the limit and the reserve, followed by the
    stage's ``largest`` entries when the plan recorded them, so the caller can
    see which tensors to shrink or move.
    """
    failing = [
        index
        for index, peak in enumerate(plan.peak_bytes)
        if peak > plan.hbm_bytes
    ]
    if not failing:
        return
    index = failing[0]
    detail = ""
    if plan.largest and plan.largest[index]:
        entries = ", ".join(
            f"{name}={size}" for name, size in plan.largest[index]
        )
        detail = f"; largest entries: {entries}"
    raise MemoryError(
        f"stage {index} peaks at {plan.peak_bytes[index]} bytes with "
        f"{plan.reserve_bytes} bytes reserved, over the {plan.hbm_bytes}-byte "
        f"limit{detail}"
    )


def _first_module(base: Any, names: Sequence[str], what: str) -> tuple[str, Any]:
    """Return the first attribute in ``names`` that is present, with its name."""
    for name in names:
        module = getattr(base, name, None)
        if module is not None:
            return name, module
    raise ValueError(
        f"cannot find the {what} on {type(base).__name__}: expected one of "
        + ", ".join(names)
    )


def _text_config(config: Any) -> Any:
    """The text config of a multimodal wrapper, or ``config`` itself."""
    text = getattr(config, "text_config", None)
    return config if text is None else text


def base_model(wrapper: Any) -> Any:
    """The decoder tower inside a family wrapper, or ``wrapper`` itself.

    The three shapes this repository measures are ``model`` (Llama, Qwen,
    Gemma), ``gpt_neox`` (Pythia) and ``transformer`` (older GPT-NeoX).  A
    caller may also pass the tower directly; having ``.layers`` is the structural
    marker either way.  Anything else is refused rather than guessed.
    """
    for attr in ("model", "gpt_neox", "transformer"):
        candidate = getattr(wrapper, attr, None)
        if candidate is not None and hasattr(candidate, "layers"):
            return candidate
    if hasattr(wrapper, "layers"):
        return wrapper
    raise ValueError(
        f"cannot locate the decoder tower on {type(wrapper).__name__}: "
        "expected .model, .gpt_neox or .transformer with .layers"
    )


def embedding(base: Any) -> Any:
    """The token embedding module of a decoder tower."""
    return _first_module(base, _EMBEDDING_ATTRS, "embedding")[1]


def final_norm(base: Any) -> Any:
    """The final layer norm of a decoder tower."""
    return _first_module(base, _FINAL_NORM_ATTRS, "final norm")[1]


def check_rope_type(config: Any) -> None:
    """Refuse a rotary configuration that is not a pure rotation.

    A multimodal wrapper is unwrapped to its ``text_config`` first; the rope
    block lives on the text tower.  ``rope_parameters`` is read first and
    ``rope_scaling`` is the fallback.  A flat block is accepted only for
    ``default``; a per-layer block is accepted only when every entry is an
    object whose ``rope_type`` is ``default`` or ``linear``.  The error names
    the offending type, so a caller can report why the checkpoint is out of
    scope rather than discovering it after the forward.
    """
    config = _text_config(config)
    block = getattr(config, "rope_parameters", None)
    if not block:
        block = getattr(config, "rope_scaling", None)
    if not block:
        raise ValueError(
            "config has no rope_parameters or rope_scaling; non-RoPE models "
            "are out of scope"
        )
    if any(isinstance(value, dict) for value in block.values()):
        for name, entry in block.items():
            if not isinstance(entry, dict):
                raise ValueError(
                    f"rope_parameters[{name!r}] is not an object; a per-layer "
                    "block must map layer types to objects"
                )
            rope_type = str(entry.get("rope_type", "default"))
            if rope_type not in ("default", "linear"):
                raise ValueError(
                    f"rope_parameters[{name!r}] uses unsupported rope_type "
                    f"{rope_type!r}; only 'default' and 'linear' are pure "
                    "rotations"
                )
        return
    rope_type = str(block.get("rope_type", "default"))
    if rope_type != "default":
        raise ValueError(
            f"rope_parameters uses unsupported rope_type {rope_type!r}; only "
            "'default' is a pure rotation"
        )


class Weights(Protocol):
    """A name-indexed source of checkpoint tensors."""

    def names(self) -> set[str]:
        """Every tensor name the source can serve."""

    def tensor(self, name: str) -> Any:
        """The tensor called ``name``, cast to the source's dtype."""


class DictWeights:
    """A weight source backed by an in-memory state dict."""

    def __init__(self, state: Mapping[str, Any], *, dtype: Any) -> None:
        self._state = dict(state)
        self._dtype = dtype

    def names(self) -> set[str]:
        return set(self._state)

    def tensor(self, name: str) -> Any:
        return self._state[name].to(self._dtype)


def _open_safetensors(path: str | Path) -> Any:
    """Open one safetensors file for reading, without loading its tensors."""
    from safetensors import safe_open

    return safe_open(str(path), framework="pt", device="cpu")


class SafetensorsWeights:
    """A weight source over a safetensors file, index or shard directory.

    With ``model.safetensors.index.json`` present the name-to-shard map comes
    from the index alone: no shard is opened in ``__init__`` or :meth:`names`,
    and :meth:`tensor` opens only the shard that owns the name.  Without an
    index every ``*.safetensors`` header is read once to build the map; the
    tensor data is still read on demand.
    """

    def __init__(self, path: str | Path, *, dtype: Any) -> None:
        self._dtype = dtype
        self._by_name = self._map_names(Path(path))
        self._names: set[str] | None = None

    @staticmethod
    def _map_names(path: Path) -> dict[str, Path]:
        if path.is_dir():
            index = path / "model.safetensors.index.json"
            if index.exists():
                data = json.loads(index.read_text(encoding="utf-8"))
                return {
                    name: path / shard
                    for name, shard in data["weight_map"].items()
                }
            files = sorted(path.glob("*.safetensors"))
        else:
            files = [path]
        mapping: dict[str, Path] = {}
        for shard in files:
            with _open_safetensors(shard) as handle:
                for name in list(handle.keys()):
                    mapping[name] = shard
        return mapping

    def names(self) -> set[str]:
        if self._names is None:
            self._names = set(self._by_name)
        return self._names

    def tensor(self, name: str) -> Any:
        with _open_safetensors(self._by_name[name]) as handle:
            return handle.get_tensor(name).to(self._dtype)


def resolve_weight(weights: Weights, name: str) -> Any:
    """The tensor for ``name``, trying the multimodal wrapper prefixes.

    A ``model.`` name may be stored under ``model.language_model.`` or
    ``language_model.`` by a conditional-generation checkpoint.  A name that
    resolves nowhere raises ``RuntimeError`` with every candidate, so a missing
    shard cannot be mistaken for a tensor the stage does not need.
    """
    candidates = [name]
    if name.startswith("model."):
        rest = name[len("model."):]
        candidates += [
            f"model.language_model.{rest}",
            f"language_model.{rest}",
        ]
    available = weights.names()
    for candidate in candidates:
        if candidate in available:
            return weights.tensor(candidate)
    raise RuntimeError(
        f"missing weight {name!r}; tried "
        + ", ".join(repr(candidate) for candidate in candidates)
    )


class SkipLayer(nn.Module):
    """A placeholder that passes the residual stream through unchanged.

    It keeps ``base.layers`` full length, so a family that selects its attention
    mask by list position (Gemma 2/3) still sees the checkpoint's global layer
    index.
    """

    def forward(self, hidden_states: Any, *args: Any, **kwargs: Any) -> Any:
        return hidden_states


@dataclass
class Stage:
    """One materialised contiguous decoder stage.

    ``model`` is the family wrapper, ``base`` its decoder tower, and
    ``real_layers`` maps the checkpoint's global layer index to the layer module
    that still holds weights.  Every other entry of ``base.layers`` is a
    :class:`SkipLayer`.  ``lo``/``hi`` are the half-open layer range and
    ``device`` is where every tensor was moved.
    """

    model: Any
    base: Any
    real_layers: dict[int, Any]
    config: Any
    lo: int
    hi: int
    device: Any


def meta_model(config: Any, dtype: Any) -> Any:
    """A family wrapper whose every parameter and buffer lives on ``meta``.

    A multimodal config is unwrapped to ``text_config`` first, so Gemma 3 is
    built as its text-only causal LM.  Every other family goes through
    ``AutoModelForCausalLM`` in eager attention, which is the implementation the
    capture assumes.
    """
    from transformers import AutoModelForCausalLM, Gemma3ForCausalLM

    text_config = _text_config(config)
    model_type = str(getattr(text_config, "model_type", ""))
    with torch.device("meta"):
        if model_type in ("gemma3", "gemma3_text"):
            return Gemma3ForCausalLM(text_config)
        return AutoModelForCausalLM.from_config(
            text_config, attn_implementation="eager", dtype=dtype
        )


def _move_to(model: Any, device: Any) -> Any:
    """Move a built stage's every tensor to ``device`` and return the model."""
    model.to(device)
    return model


def build_stage(
    weights: Weights,
    config: Any,
    lo: int,
    hi: int,
    *,
    device: Any,
    dtype: Any,
    planned_bytes: int | None = None,
) -> Stage:
    """Materialise layer range ``[lo, hi)`` with only its local weights.

    A multimodal config is unwrapped to ``text_config`` first, and the stage is
    built from, rebuilds its rotary ladder from, and records that text config:
    it is the config the stage actually runs.

    The wrapper is built on ``meta``, so the checkpoint is never allocated
    twice.  The decoder layer list keeps its full length: layers outside the
    range become :class:`SkipLayer`, which preserves any mask selection keyed by
    global layer index.  The final norm becomes ``Identity`` (the stage's output
    is pre-norm), the LM head and, for ``lo > 0``, the embedding are dropped, and
    the rotary module is rebuilt from the config.  Each kept module is loaded
    from its own ``state_dict()`` keys, so persistent buffers are requested and
    non-persistent ones such as Gemma's ``embed_scale`` are not looked up in the
    checkpoint.

    The build refuses a name the source cannot serve, any tensor left on
    ``meta``, any tensor not on ``device``, a ``real_layers`` map that is not
    exactly ``lo..hi-1``, more parameter bytes than ``planned_bytes``, and a
    failed ``validate_config`` rotary-ladder check.
    """
    config = _text_config(config)
    wrapper = meta_model(config, dtype)
    base = base_model(wrapper)
    names = {id(module): name for name, module in wrapper.named_modules()}
    layers = base.layers
    if not 0 <= lo < hi <= len(layers):
        raise ValueError(
            f"stage [{lo}, {hi}) is not a non-empty slice of the "
            f"{len(layers)} decoder layers"
        )
    real_layers = {index: layers[index] for index in range(lo, hi)}
    embed_name = ""
    embed_module = None
    if lo == 0:
        embed_module = embedding(base)
        embed_name = names[id(embed_module)]

    for index in range(len(layers)):
        if index not in real_layers:
            layers[index] = SkipLayer()

    norm_name = _first_module(base, _FINAL_NORM_ATTRS, "final norm")[0]
    setattr(base, norm_name, nn.Identity())
    if hasattr(wrapper, "lm_head"):
        wrapper.lm_head = None
    if hasattr(wrapper, "embed_out"):
        wrapper.embed_out = None
    if lo > 0:
        embed_attr = _first_module(base, _EMBEDDING_ATTRS, "embedding")[0]
        setattr(base, embed_attr, None)

    old_rotary = RM.find_rotary(wrapper)
    if old_rotary is None:
        raise RuntimeError(
            f"{type(wrapper).__name__} has no rotary module to rebuild"
        )
    rotary_path = names[id(old_rotary)]
    parent_path, _, leaf = rotary_path.rpartition(".")
    parent = wrapper.get_submodule(parent_path) if parent_path else wrapper
    setattr(parent, leaf, type(old_rotary)(config))

    modules = []
    if embed_module is not None:
        modules.append((embed_name, embed_module))
    for index in range(lo, hi):
        module = layers[index]
        modules.append((names[id(module)], module))
    for prefix, module in modules:
        state = {
            key: resolve_weight(weights, f"{prefix}.{key}")
            for key in module.state_dict()
        }
        loaded = module.load_state_dict(state, strict=False, assign=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise RuntimeError(
                f"{prefix}: missing {list(loaded.missing_keys)}, unexpected "
                f"{list(loaded.unexpected_keys)}"
            )

    if embed_module is not None and hasattr(embed_module, "scalar_embed_scale"):
        embed_module.embed_scale = torch.tensor(
            float(embed_module.scalar_embed_scale),
            dtype=embed_module.weight.dtype,
        )

    stranded = [
        name
        for name, tensor in wrapper.named_parameters()
        if tensor.device.type == "meta"
    ]
    stranded += [
        name
        for name, tensor in wrapper.named_buffers()
        if tensor.device.type == "meta"
    ]
    if stranded:
        raise RuntimeError(
            f"stage [{lo}, {hi}) still has {len(stranded)} tensor(s) on meta "
            "after loading; refusing a partly materialised stage"
        )

    _move_to(wrapper, device)
    wrapper.eval()
    wrapper.requires_grad_(False)

    target = torch.device(device)
    misplaced = [
        name
        for name, tensor in wrapper.named_parameters()
        if tensor.device != target
    ]
    misplaced += [
        name
        for name, tensor in wrapper.named_buffers()
        if tensor.device != target
    ]
    if misplaced:
        raise RuntimeError(
            f"stage [{lo}, {hi}) has {len(misplaced)} tensor(s) not on "
            f"{target}; first: {', '.join(misplaced[:3])}"
        )
    expected = set(range(lo, hi))
    if set(real_layers) != expected:
        raise RuntimeError(
            f"stage [{lo}, {hi}) kept layers {sorted(real_layers)}, expected "
            f"{sorted(expected)}"
        )
    actual = int(sum(p.numel() * p.element_size() for p in wrapper.parameters()))
    if planned_bytes is not None and actual > planned_bytes:
        raise RuntimeError(
            f"stage [{lo}, {hi}) materialised {actual} parameter bytes, over "
            f"the planned {planned_bytes}"
        )
    report = RM.validate_config(base)
    if report.get("config_matches_checkpoint") is not True:
        raise RuntimeError(
            f"stage [{lo}, {hi}) failed the rotary ladder check: "
            f"config_matches_checkpoint="
            f"{report.get('config_matches_checkpoint')!r}"
        )
    return Stage(
        model=wrapper,
        base=base,
        real_layers=real_layers,
        config=config,
        lo=lo,
        hi=hi,
        device=target,
    )


def _config_int(config: Any, *names: str) -> int:
    for name in names:
        if isinstance(config, Mapping):
            value = config.get(name)
        else:
            value = getattr(config, name, None)
        if value is not None:
            return int(value)
    raise ValueError(f"config has none of {', '.join(names)}")


def plan_from_model(
    meta_model: Any,
    config: Any,
    *,
    dtype_bytes: int,
    n_stages: int,
    max_tokens: int,
    reserve_bytes: int,
    hbm_bytes: int,
) -> StagePlan:
    """Plan the stages from a meta model, before any weights are downloaded.

    A multimodal config is unwrapped to ``text_config`` first: its width and
    layer count live on the text tower.  Every parameter of each decoder layer
    is charged to that layer, and the embedding is charged to stage 0.  The LM
    head and the final norm are excluded because the forward deletes them.
    Activations are estimated at ``T = max_tokens`` from the hidden width, the
    attention score matrix and the MLP width.  ``largest`` records the three
    biggest parameter names per stage.
    """
    config = _text_config(config)
    base = base_model(meta_model)
    layers = list(getattr(base, "layers", ()))
    if not layers:
        raise ValueError(f"{type(base).__name__} has no decoder layers")
    embed_name, embed_module = _first_module(
        base, _EMBEDDING_ATTRS, "embedding"
    )
    embed_items = [
        (f"{embed_name}.{name}", int(param.numel()) * dtype_bytes)
        for name, param in embed_module.named_parameters()
    ]
    layer_items = [
        [
            (f"layers.{index}.{name}", int(param.numel()) * dtype_bytes)
            for name, param in layer.named_parameters()
        ]
        for index, layer in enumerate(layers)
    ]
    layer_bytes = [sum(size for _, size in items) for items in layer_items]
    embed_bytes = sum(size for _, size in embed_items)

    hidden = _config_int(config, "hidden_size", "n_embd")
    intermediate = _config_int(config, "intermediate_size", "ffn_hidden_size")
    n_heads = _config_int(config, "num_attention_heads", "n_head")
    tokens = int(max_tokens)
    activation_bytes = (
        4 * tokens * hidden * dtype_bytes
        + n_heads * tokens * tokens * dtype_bytes
        + tokens * intermediate * dtype_bytes
    )

    plan = plan_stages(
        layer_bytes,
        embed_bytes,
        n_stages=n_stages,
        activation_bytes=activation_bytes,
        reserve_bytes=reserve_bytes,
        hbm_bytes=hbm_bytes,
    )
    largest: list[tuple[tuple[str, int], ...]] = []
    for lo, hi in plan.ranges:
        entries = list(embed_items) if lo == 0 else []
        for items in layer_items[lo:hi]:
            entries.extend(items)
        entries.sort(key=lambda item: (-item[1], item[0]))
        largest.append(tuple(entries[:3]))
    return StagePlan(
        ranges=plan.ranges,
        stage_bytes=plan.stage_bytes,
        peak_bytes=plan.peak_bytes,
        activation_bytes=plan.activation_bytes,
        reserve_bytes=plan.reserve_bytes,
        hbm_bytes=plan.hbm_bytes,
        fits=plan.fits,
        largest=tuple(largest),
    )


def expected_geometry(
    model: Any,
    config: Any,
    *,
    model_id: str,
    revision: str | None,
    prompt_sha256: Sequence[str],
    max_tokens: int,
    adapter: str,
) -> dict:
    """The geometry block a stage must reproduce, read from the live model.

    This mirrors ``tpu_extract._expected_manifest`` without reading the
    checkpoint.  A multimodal config is unwrapped to ``text_config`` first; every
    field and the fresh rotary come from the text tower, matching what
    ``build_stage`` records on ``Stage.config``.  The rotary class is
    instantiated from the config on CPU, the same construction ``build_stage``
    uses, so the rebuilt ladders are bit-identical.  Both branches record
    ``layer_types`` exactly as the manifest does (``list(config.layer_types) or
    None``); a flat model records its declared theta, a per-layer model records
    ``theta=None``.
    """
    config = _text_config(config)
    attns = RM.attention_modules(model)
    if not attns:
        raise RuntimeError(f"{model_id}: no attention modules")
    head_dim = RM.head_dim_of(attns[0], config)
    n_heads = RM.n_heads_of(attns[0], config)
    n_kv = None
    k_proj = getattr(attns[0], "k_proj", None)
    if k_proj is not None and getattr(k_proj, "weight", None) is not None:
        n_kv = int(k_proj.weight.shape[0] // head_dim)

    rp = dict(getattr(config, "rope_parameters", None) or {})
    per_layer = any(isinstance(value, dict) for value in rp.values())
    layer_types = list(getattr(config, "layer_types", None) or []) or None
    if per_layer:
        partial = 1.0
        rope_theta: float | None = None
    else:
        partial = float(rp.get("partial_rotary_factor", 1.0))
        rope_theta = float(rp.get("rope_theta", 10000.0))
    rope_dim = int(head_dim * partial)

    n_layers = int(getattr(config, "num_hidden_layers", 0))
    rot = RM.find_rotary(model)
    if rot is None:
        raise RuntimeError(f"{model_id}: no rotary module")
    fresh = type(rot)(config)
    if hasattr(fresh, "inv_freq"):
        ladder = RM._as_numpy(fresh.inv_freq)
        freqs = np.tile(ladder, (n_layers, 1))
    else:
        if not layer_types:
            raise RuntimeError(
                f"{model_id}: rotary module stores per-type ladders but the "
                "config has no layer_types"
            )
        freqs = RM._rotary_layer_ladders(fresh, layer_types, rope_dim)

    qk_norm = any(
        hasattr(attn, "q_norm") or hasattr(attn, "k_norm") for attn in attns
    )
    return {
        "model_id": model_id,
        "revision": revision,
        "adapter": adapter,
        "model_type": str(getattr(config, "model_type", "")),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "head_dim": head_dim,
        "rope_dim": rope_dim,
        "qk_norm": bool(qk_norm),
        "rope_theta": rope_theta,
        "rope_parameters": rp,
        "layer_types": layer_types,
        "freqs_by_layer": [[float(value) for value in row] for row in freqs],
        "prompt_sha256": list(prompt_sha256),
        "max_tokens": int(max_tokens),
    }


def canonical_json(value: Any) -> str:
    """Deterministic JSON: sorted keys, no insignificant whitespace."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def plan_sha256(payload: Mapping[str, Any]) -> str:
    """The SHA-256 of ``payload``'s canonical JSON, as hex."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def run_key(expected: Mapping[str, Any], prompt_digest: str, dtype: str) -> str:
    """The identity of one measurement run."""
    return plan_sha256(
        {"expected": expected, "prompt_digest": prompt_digest, "dtype": dtype}
    )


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
) -> dict:
    """The JSON-native payload written beside the checkpoint.

    ``estimated_chunk_bytes`` is the size of the captured tensor block:
    prompts times layers times two projections (q and k) times heads times
    tokens times head width times four bytes.
    """
    layers = [int(layer) for layer in capture_layers]
    estimated_chunk_bytes = (
        int(n_prompts)
        * len(layers)
        * 2
        * int(n_heads)
        * int(max_tokens)
        * int(head_dim)
        * 4
    )
    return {
        "schema": _PLAN_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": model_id,
        "revision": revision,
        "dtype": dtype,
        "max_tokens": int(max_tokens),
        "n_stages": len(plan.ranges),
        "capture_layers": layers,
        "n_prompts": int(n_prompts),
        "prompt_digest": prompt_digest,
        "estimated_chunk_bytes": estimated_chunk_bytes,
        "torch_xla": xla_version,
        "expected": expected,
        "run_key": run_key,
        "ranges": [[int(lo), int(hi)] for lo, hi in plan.ranges],
        "stage_bytes": [int(size) for size in plan.stage_bytes],
        "peak_bytes": [int(size) for size in plan.peak_bytes],
        "activation_bytes": int(plan.activation_bytes),
        "reserve_bytes": int(plan.reserve_bytes),
        "hbm_bytes": int(plan.hbm_bytes),
        "fits": bool(plan.fits),
        "largest": [
            [[name, int(size)] for name, size in stage] for stage in plan.largest
        ],
    }


def write_plan(path: str | Path, payload: dict) -> dict:
    """Write ``payload`` atomically with its digest and return what was written.

    The digest covers the canonical JSON of the payload without
    ``plan_sha256``.  The returned value is the parsed file, so tuples become
    lists and ``read_plan`` compares equal to it.
    """
    target = Path(path)
    body = {key: value for key, value in payload.items() if key != "plan_sha256"}
    written = dict(body)
    written["plan_sha256"] = plan_sha256(body)
    text = json.dumps(written, indent=2, sort_keys=True) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, target)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise
    return json.loads(text)


def read_plan(path: str | Path) -> dict:
    """Read a plan and refuse it unless its ``plan_sha256`` reproduces."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    stored = data.get("plan_sha256")
    body = {key: value for key, value in data.items() if key != "plan_sha256"}
    actual = plan_sha256(body)
    if stored != actual:
        raise ValueError(
            f"plan_sha256 mismatch in {path}: stored {stored!r}, computed "
            f"{actual!r}"
        )
    return data


def prompt_payload(
    tokenizer: Any, prompts: Sequence[str], max_tokens: int
) -> dict:
    """Tokenise every prompt once, in the parent, and freeze the result.

    Each text is passed to ``tokenizer`` exactly once with
    ``return_tensors="pt"``, truncated to ``max_tokens``, and recorded with its
    UTF-8 hash, character count, token ids and length.  ``digest`` covers
    ``max_tokens`` and the rows, so a stage that re-tokenised a prompt could not
    reproduce the run key and a hand-edited file is refused by
    :func:`read_prompts`.
    """
    rows: list[dict] = []
    for index, text in enumerate(prompts):
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        token_ids = [int(value) for value in ids[0, : int(max_tokens)].tolist()]
        rows.append(
            {
                "index": index,
                "sha256": TX._sha256_bytes(text.encode("utf-8")),
                "n_chars": len(text),
                "token_ids": token_ids,
                "n_tokens": len(token_ids),
            }
        )
    body = {"max_tokens": int(max_tokens), "prompts": rows}
    digest = TX._sha256_bytes(canonical_json(body).encode("utf-8"))
    return {
        "schema": _PROMPTS_SCHEMA,
        "max_tokens": int(max_tokens),
        "prompt_sha256": [row["sha256"] for row in rows],
        "prompts": rows,
        "digest": digest,
    }


def _atomic_json(payload: Mapping[str, Any], path: Path) -> None:
    """Write ``payload`` as sorted JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_prompts(path: str | Path, payload: dict) -> None:
    """Write a prompt payload atomically."""
    _atomic_json(payload, Path(path))


def read_prompts(path: str | Path) -> dict:
    """Read a prompt payload, refusing a foreign schema or a stale digest.

    The digest is recomputed over the loaded rows, not trusted, so editing a
    token id by hand cannot change what the stage will run.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(data).__name__}")
    if data.get("schema") != _PROMPTS_SCHEMA:
        raise ValueError(
            f"{path}: schema is {data.get('schema')!r}, expected "
            f"{_PROMPTS_SCHEMA!r}"
        )
    body = {
        "max_tokens": int(data["max_tokens"]),
        "prompts": data["prompts"],
    }
    actual = TX._sha256_bytes(canonical_json(body).encode("utf-8"))
    if data.get("digest") != actual:
        raise ValueError(
            f"{path}: digest mismatch: stored {data.get('digest')!r}, computed "
            f"{actual!r}"
        )
    return data


def boundary_paths(
    root: str | Path, after_layer: int, prompt: int
) -> tuple[Path, Path]:
    """The ``.npz`` and sidecar paths of the boundary after ``after_layer``.

    Filenames follow the spec: they name the layer they follow, never the
    stage, so a different split can reuse them.  ``root`` is the extraction
    output directory.
    """
    directory = (
        Path(root)
        / "pipeline"
        / "boundaries"
        / f"after-layer-{int(after_layer):03d}"
    )
    stem = f"prompt-{int(prompt):02d}"
    return directory / f"{stem}.npz", directory / f"{stem}.json"


def _boundary_array(values: Any) -> np.ndarray:
    """``values`` as a float32 ``(1, T, H)`` numpy array."""
    if torch.is_tensor(values):
        values = values.detach().to("cpu").float().numpy()
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != 1:
        raise ValueError(
            f"boundary values must be (1, T, H), got shape {array.shape}"
        )
    return array


def write_boundary(
    root: str | Path,
    *,
    after_layer: int,
    prompt: int,
    values: Any,
    source_dtype: str,
) -> dict:
    """Store one boundary as float32 ``(1, T, H)`` and return its sidecar row.

    ``values`` may be a torch tensor, which is detached and moved to CPU.  The
    ``.npz`` is written atomically first and the sidecar last, so a consumer
    that sees the sidecar sees a complete file.  The sidecar's ``path`` is
    relative to ``root``.
    """
    root_path = Path(root)
    array = _boundary_array(values)
    path, sidecar_path = boundary_paths(root_path, after_layer, prompt)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            schema=np.asarray(_BOUNDARY_SCHEMA),
            values=array,
            n_tokens=np.asarray(int(array.shape[1])),
            hidden_size=np.asarray(int(array.shape[2])),
            after_layer=np.asarray(int(after_layer)),
            prompt=np.asarray(int(prompt)),
            source_dtype=np.asarray(str(source_dtype)),
        )
    os.replace(temporary, path)
    row = {
        "path": path.relative_to(root_path).as_posix(),
        "sha256": TX.sha256_file(path),
        "shape": [int(size) for size in array.shape],
        "n_tokens": int(array.shape[1]),
        "after_layer": int(after_layer),
        "prompt": int(prompt),
        "source_dtype": str(source_dtype),
    }
    _atomic_json(row, sidecar_path)
    return row


def read_boundary(
    root: str | Path,
    *,
    after_layer: int,
    prompt: int,
    n_tokens: int,
    timeout_s: float,
    producer_rank: int,
    error_path: str | Path | None = None,
) -> np.ndarray:
    """Wait for one boundary and return its float32 ``(1, T, H)`` values.

    A producer that died on a catchable exception leaves an error marker; it is
    checked before the wait and again on every poll, so a downstream stage
    raises at once instead of polling to the timeout even when the marker
    appears after the wait starts.  Otherwise the sidecar is polled every 0.2 s.
    Once it exists, a ``n_tokens`` or hash disagreement is an immediate error:
    retrying would hide a corrupted or foreign file.
    """

    def producer_error() -> None:
        if error_path is not None and Path(error_path).exists():
            raise RuntimeError(
                f"{error_path}: producer failed: "
                f"{Path(error_path).read_text(encoding='utf-8')}"
            )

    producer_error()
    path, sidecar_path = boundary_paths(root, after_layer, prompt)
    deadline = time.monotonic() + float(timeout_s)
    while not sidecar_path.exists():
        producer_error()
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"rank {producer_rank} did not write prompt {prompt} in "
                f"{path.parent.name} within {timeout_s} s; expected "
                f"{sidecar_path}"
            )
        time.sleep(_BOUNDARY_POLL_S)
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if int(sidecar.get("n_tokens", -1)) != int(n_tokens):
        raise RuntimeError(
            f"{path}: n_tokens {sidecar.get('n_tokens')!r} does not match the "
            f"prompt's {int(n_tokens)}"
        )
    if not path.exists() or TX.sha256_file(path) != sidecar.get("sha256"):
        raise RuntimeError(f"{path}: hash does not match the sidecar")
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["values"])


def verify_boundary(
    root: str | Path, after_layer: int, prompt: int, n_tokens: int
) -> bool:
    """The non-blocking resume check: whether this boundary can be reused.

    Returns ``False`` - never raises - for a missing file, a sidecar that does
    not parse, a hash that does not match, or a length that differs or cannot be
    read as an integer.
    """
    path, sidecar_path = boundary_paths(root, after_layer, prompt)
    if not path.exists() or not sidecar_path.exists():
        return False
    try:
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if not isinstance(sidecar, dict):
            return False
        if TX.sha256_file(path) != sidecar.get("sha256"):
            return False
        return int(sidecar.get("n_tokens", -1)) == int(n_tokens)
    except (OSError, ValueError, TypeError):
        return False


def read_rank(path: str | Path) -> dict:
    """Read one rank manifest, refusing a foreign schema or a missing key.

    This is deliberately minimal: a merge only needs the identity fields and
    the two row lists, and a truncated manifest must be named rather than
    producing a ``KeyError`` deep in the merge.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"{path}: expected a JSON object, got {type(data).__name__}"
        )
    if data.get("schema") != _RANK_SCHEMA:
        raise ValueError(
            f"{path}: schema is {data.get('schema')!r}, expected {_RANK_SCHEMA!r}"
        )
    required = (
        "schema",
        "rank",
        "range",
        "run_key",
        "plan_sha256",
        "expected",
        "dtype",
        "backend",
        "chunks",
        "boundaries",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{path}: rank manifest is missing {missing}")
    return data


def merge_manifests(
    out: str | Path,
    plan: dict,
    prompts: dict,
) -> dict:
    """Fold every live rank manifest into one extraction manifest.

    A rank contributes only when its ``run_key`` matches the plan.  A matching
    key with a different geometry is tampering and is named rather than mixed
    in.  ``plan_sha256`` is recorded for provenance but is deliberately not a
    filter: the stage count and ranges are not part of a run's identity, so a
    chunk at ``(prompt, layer)`` means the same thing whichever stage wrote it.

    Two rows for one key with different claimed hashes are a hard conflict;
    last-writer-wins would hide tampering.  A row whose file is missing or whose
    bytes disagree with its claim is dropped, so the merge is incomplete and a
    rerun can replace it.  The result follows ``tpu_extract.SCHEMA`` so the
    existing readers keep working; ``sharding`` and ``pipeline`` are extra
    blocks those readers ignore.
    """
    out = Path(out)
    pipeline_dir = out / "pipeline"

    claimed: dict[tuple[int, int], dict] = {}
    kept_ranks: set[int] = set()
    rank_manifests: list[str] = []
    for path in sorted(pipeline_dir.glob("rank-*.json")):
        if ".error" in path.name:
            continue
        rank = read_rank(path)
        if rank.get("run_key") != plan["run_key"]:
            continue
        if rank.get("expected") != plan["expected"]:
            raise RuntimeError(
                f"{path}: expected geometry does not match the plan's expected"
            )
        kept_ranks.add(int(rank["rank"]))
        rank_manifests.append(path.relative_to(out).as_posix())
        for row in rank.get("chunks", []):
            key = (int(row["prompt"]), int(row["layer"]))
            previous = claimed.get(key)
            if previous is not None and previous["sha256"] != row["sha256"]:
                raise RuntimeError(
                    f"conflicting sha256 for prompt {key[0]}, layer {key[1]}: "
                    f"{previous['sha256']!r} and {row['sha256']!r}"
                )
            claimed[key] = dict(row)

    chunks = [
        row
        for key, row in sorted(claimed.items())
        if (out / row["path"]).is_file()
        and TX.sha256_file(out / row["path"]) == row["sha256"]
    ]
    present = {(int(row["prompt"]), int(row["layer"])) for row in chunks}
    complete = all(
        (prompt, layer) in present
        for prompt in range(int(plan["n_prompts"]))
        for layer in plan["capture_layers"]
    )
    missing_ranks = [
        rank for rank in range(int(plan["n_stages"])) if rank not in kept_ranks
    ]

    info = TX.backend_info()
    now = TX._utc_now()
    manifest_path = out / "manifest.json"
    created = now
    if manifest_path.exists():
        with suppress(OSError, ValueError, TypeError):
            created = str(TX.read_manifest(manifest_path).get("created_utc") or now)

    sharding = {
        "mode": "pipeline",
        "n_stages": int(plan["n_stages"]),
        "world_size": int(plan["n_stages"]),
        "ranges": [[int(lo), int(hi)] for lo, hi in plan["ranges"]],
        "plan_sha256": plan["plan_sha256"],
        "stage_bytes": [int(size) for size in plan["stage_bytes"]],
        "peak_bytes": [int(size) for size in plan["peak_bytes"]],
        "hbm_bytes": int(plan["hbm_bytes"]),
        "reserve_bytes": int(plan["reserve_bytes"]),
        "transport": "file-boundary",
        "boundary_root": "pipeline/boundaries",
    }
    merged = {
        "schema": TX.SCHEMA,
        "created_utc": created,
        "updated_utc": now,
        "completed_utc": now if complete else None,
        "complete": complete,
        "backend": info["backend"],
        "backend_info": info,
        "dtype": str(plan["dtype"]),
        "world_size": int(plan["n_stages"]),
        "sharding": sharding,
        "prompts": prompts["prompts"],
        "chunks": chunks,
        "expected_layers": list(plan["capture_layers"]),
        **plan["expected"],
        "pipeline": {
            "rank_manifests": rank_manifests,
            "backend_info": info,
            "torch_xla": plan["torch_xla"],
            "missing_ranks": missing_ranks,
        },
    }
    TX._atomic_json(merged, manifest_path)
    return merged


def write_rank_error(
    out: str | Path,
    rank: int,
    stage_range: Sequence[int],
    exc: BaseException,
) -> None:
    """Write the marker a downstream rank polls before its boundary.

    ``run_stage`` and the XLA worker share this writer, so a failure before the
    forward (the HBM re-check, a missing tensor, a bad config) aborts the next
    stage immediately instead of letting it poll to the timeout.
    """
    _atomic_json(
        {
            "schema": _RANK_ERROR_SCHEMA,
            "rank": int(rank),
            "stage": [int(stage_range[0]), int(stage_range[1])],
            "exception": type(exc).__name__,
            "message": str(exc),
            "timestamp": TX._utc_now(),
        },
        Path(out) / "pipeline" / f"rank-{int(rank)}.error.json",
    )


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
) -> dict:
    """Run one stage's assigned layers for every prompt and write its manifest.

    The plan is checked before any work: the assigned range, the geometry the
    stage will record, the run key over geometry/digest/dtype and finally the
    plan's own digest.  Rank 0 feeds ``input_ids`` through its embedding; later
    ranks wait for the previous stage's boundary and feed ``inputs_embeds``.
    Each prompt is skipped on resume only when its output boundary and every
    selected local chunk hash-match, and a partial recompute keeps the chunks
    that still match.  Every failure leaves a named error marker, so a consumer
    waiting on this rank fails immediately instead of polling to a timeout.
    """
    rank = int(rank)
    out = Path(out)
    pipeline_dir = out / "pipeline"
    rank_path = pipeline_dir / f"rank-{rank}.json"
    stage_range = [int(stage.lo), int(stage.hi)]

    try:
        ranges = plan["ranges"]
        if not 0 <= rank < len(ranges):
            raise RuntimeError(f"rank {rank} has no assigned range in the plan")
        assigned = ranges[rank]
        lo, hi = int(assigned[0]), int(assigned[1])
        if (lo, hi) != (stage.lo, stage.hi):
            raise RuntimeError(
                f"rank {rank} was assigned range {(lo, hi)} but the stage owns "
                f"{tuple(stage_range)}"
            )

        expected = TX._expected_manifest(
            RM.Loaded(
                plan["model_id"], stage.model, None, revision=plan["revision"]
            ),
            [],
            plan["max_tokens"],
            prompt_sha256=prompts["prompt_sha256"],
        )
        if expected != plan["expected"]:
            raise RuntimeError(
                f"rank {rank}: expected geometry does not match the plan's"
            )
        actual_key = run_key(expected, prompts["digest"], str(plan["dtype"]))
        if actual_key != plan["run_key"]:
            raise RuntimeError(
                f"rank {rank}: run_key {actual_key} does not match the plan's "
                f"{plan['run_key']!r}"
            )
        body = {key: value for key, value in plan.items() if key != "plan_sha256"}
        if plan_sha256(body) != plan.get("plan_sha256"):
            raise RuntimeError(f"rank {rank}: plan_sha256 does not match the body")

        dtype = str(plan["dtype"])
        backend = "xla" if is_xla else "cpu"
        requested = sorted({int(layer) for layer in layers})
        n_layers = int(
            getattr(stage.config, "num_hidden_layers", expected["n_layers"])
        )
        outside = [layer for layer in requested if not 0 <= layer < n_layers]
        if outside:
            raise ValueError(
                f"layers {outside} are outside the {n_layers}-layer model"
            )
        selected = sorted(set(requested) & set(range(lo, hi)))

        reusable: dict[tuple[int, int], dict] = {}
        if resume:
            for path in sorted(pipeline_dir.glob("rank-*.json")):
                if ".error" in path.name:
                    continue
                previous = read_rank(path)
                if previous.get("run_key") != plan["run_key"]:
                    continue
                for chunk in previous.get("chunks", []):
                    key = (int(chunk["prompt"]), int(chunk["layer"]))
                    file = out / chunk["path"]
                    if file.exists() and TX.sha256_file(file) == chunk.get("sha256"):
                        reusable[key] = dict(chunk)

        chunks: list[dict] = []
        boundaries: list[dict] = []

        def put_chunk(row: dict) -> None:
            key = (int(row["prompt"]), int(row["layer"]))
            chunks[:] = [
                chunk
                for chunk in chunks
                if (int(chunk["prompt"]), int(chunk["layer"])) != key
            ]
            chunks.append(row)

        def put_boundary(row: dict) -> None:
            prompt = int(row["prompt"])
            boundaries[:] = [
                boundary for boundary in boundaries if int(boundary["prompt"]) != prompt
            ]
            boundaries.append(row)

        def write_manifest() -> dict:
            current = {
                "schema": _RANK_SCHEMA,
                "rank": rank,
                "range": [lo, hi],
                "run_key": plan["run_key"],
                "plan_sha256": plan["plan_sha256"],
                "expected": expected,
                "dtype": dtype,
                "backend": backend,
                "chunks": sorted(
                    chunks, key=lambda row: (row["prompt"], row["layer"])
                ),
                "boundaries": sorted(boundaries, key=lambda row: row["prompt"]),
            }
            _atomic_json(current, rank_path)
            return current

        current: dict = {}
        for prompt_index, prompt_row in enumerate(prompts["prompts"]):
            n_tokens = int(prompt_row["n_tokens"])
            boundary_ok = verify_boundary(out, hi - 1, prompt_index, n_tokens)
            chunks_ok = all(
                (prompt_index, layer) in reusable for layer in selected
            )
            if resume and boundary_ok and chunks_ok:
                for layer in selected:
                    put_chunk(dict(reusable[(prompt_index, layer)]))
                _, sidecar = boundary_paths(out, hi - 1, prompt_index)
                put_boundary(json.loads(sidecar.read_text(encoding="utf-8")))
                current = write_manifest()
                continue

            captured: dict[int, tuple[Any, Any]] = {}
            handles = []
            try:
                for layer in selected:
                    module = RM.attention_modules(stage.real_layers[layer])[0]
                    projector = RM._qkv_projector(module)

                    def hook(
                        module: Any,
                        args: Sequence[Any],
                        kwargs: Mapping[str, Any],
                        layer: int = layer,
                        projector: Any = projector,
                        store: dict[int, tuple[Any, Any]] = captured,
                    ) -> None:
                        x = args[0] if args else kwargs["hidden_states"]
                        store[layer] = projector(x)

                    handles.append(
                        module.register_forward_pre_hook(hook, with_kwargs=True)
                    )

                with torch.no_grad():
                    forward_kwargs: dict[str, Any] = {
                        "position_ids": torch.arange(
                            n_tokens, device=device
                        ).unsqueeze(0),
                        "use_cache": False,
                        "return_dict": True,
                    }
                    if rank == 0:
                        forward_kwargs["input_ids"] = torch.tensor(
                            [prompt_row["token_ids"]],
                            dtype=torch.long,
                            device=device,
                        )
                    else:
                        previous_stream = read_boundary(
                            out,
                            after_layer=lo - 1,
                            prompt=prompt_index,
                            n_tokens=n_tokens,
                            timeout_s=timeout_s,
                            producer_rank=rank - 1,
                            error_path=(
                                out / "pipeline" / f"rank-{rank - 1}.error.json"
                            ),
                        )
                        forward_kwargs["inputs_embeds"] = torch.from_numpy(
                            previous_stream
                        ).to(device)
                    output = stage.base(**forward_kwargs)
                if is_xla:  # pragma: no cover - requires torch_xla
                    import torch_xla.core.xla_model as xm

                    xm.mark_step()
            finally:
                for handle in handles:
                    handle.remove()

            for layer in selected:
                if resume and (prompt_index, layer) in reusable:
                    put_chunk(dict(reusable[(prompt_index, layer)]))
                    continue
                q, k = captured[layer]
                q_np, k_np = RM.head_arrays(
                    q, k, int(expected["head_dim"]), int(expected["n_heads"])
                )
                put_chunk(TX.write_chunk(out, prompt_index, layer, q_np, k_np))

            hidden = (
                output.last_hidden_state
                if not isinstance(output, tuple)
                else output[0]
            )
            put_boundary(
                write_boundary(
                    out,
                    after_layer=hi - 1,
                    prompt=prompt_index,
                    values=hidden,
                    source_dtype=dtype,
                )
            )
            current = write_manifest()

        if not prompts["prompts"]:
            current = write_manifest()
        return current
    except Exception as exc:
        write_rank_error(out, rank, stage_range, exc)
        raise


def xla_present() -> bool:
    """Whether ``torch_xla`` is installed, without importing it."""
    return importlib.util.find_spec("torch_xla") is not None


def xla_version() -> str:
    """The installed torch_xla version, or ``""`` when it is absent."""
    if not xla_present():
        return ""
    try:
        return importlib.metadata.version("torch_xla")
    except importlib.metadata.PackageNotFoundError:
        return ""


def run_local(
    plan: dict,
    prompts: dict,
    snapshot: str | Path,
    out: str | Path,
    *,
    dtype: str,
    layers: Sequence[int],
    resume: bool,
    timeout_s: float,
) -> None:
    """Run every stage in rank order on CPU; correctness, not a memory claim."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(str(snapshot))
    torch_dtype = getattr(torch, str(dtype))
    weights = SafetensorsWeights(snapshot, dtype=torch_dtype)
    for rank, (lo, hi) in enumerate(plan["ranges"]):
        stage = build_stage(
            weights,
            config,
            int(lo),
            int(hi),
            device="cpu",
            dtype=torch_dtype,
            planned_bytes=int(plan["stage_bytes"][rank]),
        )
        run_stage(
            stage,
            plan,
            prompts,
            rank=rank,
            out=out,
            layers=layers,
            resume=resume,
            device="cpu",
            is_xla=False,
            timeout_s=timeout_s,
        )


def run_xla(  # pragma: no cover - needs a TPU
    plan: dict,
    prompts: dict,
    snapshot: str | Path,
    out: str | Path,
    *,
    dtype: str,
    layers: Sequence[int],
    resume: bool,
    timeout_s: float,
) -> None:
    """Spawn one process per stage; each holds only its own decoder layers."""
    from torch_xla.distributed import xla_multiprocessing as xmp

    xmp.spawn(
        _xla_worker,
        args=(plan, prompts, snapshot, out, dtype, layers, resume, timeout_s),
        nprocs=int(plan["n_stages"]),
        start_method="spawn",
    )


def _xla_worker(  # pragma: no cover - needs a TPU
    index: int,
    plan: dict,
    prompts: dict,
    snapshot: str | Path,
    out: str | Path,
    dtype: str,
    layers: Sequence[int],
    resume: bool,
    timeout_s: float,
) -> None:
    import torch_xla.core.xla_model as xm
    from transformers import AutoConfig

    rank = int(index)
    lo, hi = (int(value) for value in plan["ranges"][rank])
    try:
        device = xm.xla_device()
        limit = int(plan["hbm_bytes"])
        try:
            try:
                info = xm.get_memory_info()
            except TypeError:
                info = xm.get_memory_info(device)
            limit = min(int(info["bytes_limit"]), limit)
        except (AttributeError, KeyError, TypeError):
            # The plan's configured limit is the fallback the spec records.
            pass
        peak = int(plan["peak_bytes"][rank])
        if peak > limit:
            raise RuntimeError(
                f"rank {rank}: planned peak {peak} exceeds the device limit "
                f"{limit}"
            )

        config = AutoConfig.from_pretrained(str(snapshot))
        torch_dtype = getattr(torch, str(dtype))
        weights = SafetensorsWeights(snapshot, dtype=torch_dtype)
        stage = build_stage(
            weights,
            config,
            lo,
            hi,
            device=device,
            dtype=torch_dtype,
            planned_bytes=int(plan["stage_bytes"][rank]),
        )
    except Exception as exc:
        write_rank_error(out, rank, (lo, hi), exc)
        raise
    run_stage(
        stage,
        plan,
        prompts,
        rank=rank,
        out=out,
        layers=layers,
        resume=resume,
        device=device,
        is_xla=True,
        timeout_s=timeout_s,
    )
