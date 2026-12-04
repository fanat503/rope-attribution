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
``expected_geometry`` rebuilds the rotary ladder from the config with the same
class ``build_stage`` uses, so the plan's ``freqs_by_layer`` is bit-identical to
the stage's.  ``plan_payload``/``write_plan``/``read_plan`` serialise the plan as
canonical JSON with a SHA-256 over everything but the digest itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rope_attribution import real_model as RM

_INFEASIBLE = float("inf")

_EMBEDDING_ATTRS = ("embed_tokens", "embed_in", "wte")
_FINAL_NORM_ATTRS = ("norm", "final_layer_norm", "ln_f")
_PLAN_SCHEMA = "rope_attribution/tpu_pipeline_plan/v1"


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

    ``rope_parameters`` is read first and ``rope_scaling`` is the fallback.  A
    flat block is accepted only for ``default``; a per-layer block is accepted
    only when every entry is an object whose ``rope_type`` is ``default`` or
    ``linear``.  The error names the offending type, so a caller can report why
    the checkpoint is out of scope rather than discovering it after the
    forward.
    """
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

    Every parameter of each decoder layer is charged to that layer, and the
    embedding is charged to stage 0.  The LM head and the final norm are
    excluded because the forward deletes them.  Activations are estimated at
    ``T = max_tokens`` from the hidden width, the attention score matrix and the
    MLP width.  ``largest`` records the three biggest parameter names per stage.
    """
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
    checkpoint.  The rotary class is instantiated from the config on CPU, the
    same construction ``build_stage`` uses, so the rebuilt ladders are
    bit-identical.  A flat model records its declared theta and no
    ``layer_types``; a per-layer model records ``theta=None`` and the config's
    layer list.
    """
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
    if per_layer:
        partial = 1.0
        layer_types: list[str] | None = list(
            getattr(config, "layer_types", None) or []
        )
        rope_theta: float | None = None
    else:
        partial = float(rp.get("partial_rotary_factor", 1.0))
        layer_types = None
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
