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
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

_INFEASIBLE = float("inf")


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
