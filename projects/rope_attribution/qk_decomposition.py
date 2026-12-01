"""Exact decomposition of the RoPE QK form into per-frequency rank-two terms.

The paper decomposes the *score* into per-pair sinusoids.  The bilinear form
behind it decomposes too, and the matrix version is what makes the number of
degrees of freedom visible.

For one head, let ``W_Q`` and ``W_K`` be the ``d x d`` query and key
projections, ``r = 2 n`` the rotary width, ``P_k`` the projector on the two
channels of pair ``k``, ``P_tail`` the projector on the unrotated channels, and
``J`` the 90-degree rotation on each pair.  With
``R_delta`` the block-diagonal RoPE rotation,

    W_Q^T R_delta W_K
      = C_tail + sum_{k<n} [ cos(delta theta_k) C_k + sin(delta theta_k) S_k ]

    C_tail = W_Q^T P_tail W_K
    C_k    = W_Q^T P_k W_K
    S_k    = W_Q^T P_k J W_K

Every ``C_k`` and ``S_k`` has rank at most two, because it factors through the
two rows ``P_k`` keeps.  ``C_tail`` has rank at most ``d - r``.  The identity is
exact, not an approximation, and it is the matrix-level statement of which the
per-pair closed form is the scalar shadow:

    q^T C_k k = A_k,      q^T S_k k = B_k.

Two consequences matter for the paper.

1. **Bounded complexity.**  The score profile ``delta -> s(delta)`` is a
   trigonometric polynomial with at most ``n`` frequencies plus a constant, so
   it has at most ``2n + 1`` degrees of freedom -- not one per distance.
2. **A finite grid does not determine the profile.**  Evaluation at ``M``
   distinct distances is a linear map from a space of dimension at most
   ``2n + 1``.  When ``M < 2n + 1`` that map has a nontrivial kernel: a nonzero
   profile can vanish on every measured distance.  The paper therefore reports
   a rate on a named grid and never claims to have reconstructed the profile.

The module is deliberately model-free.  ``measure`` reads only the ``q_proj``
and ``k_proj`` matrices of the three canonical checkpoints --- or of the rows
named explicitly with ``--models`` --- and neither runs a forward pass nor needs
a GPU.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rope_attribution.rope import inv_freq

__all__ = [
    "SCHEMA",
    "qk_terms",
    "qk_factors",
    "qk_form",
    "rotation_matrix",
    "score_from_terms",
    "score_from_factors",
    "pair_rank",
    "tail_rank",
    "evaluation_matrix",
    "sampling_diagnosis",
    "frequency_support",
    "CANONICAL",
    "select_models",
    "measure",
    "write_results",
    "main",
]

SCHEMA = "rope_attribution/qk_decomposition/v1"

#: The checkpoints the paper's 558 layer-heads are measured on.
#:
#: This is a frozen evidence set, not "whatever the registry currently calls a
#: baseline".  Promoting a checkpoint --- as the 410M row was promoted for the
#: window campaign --- must not silently extend a committed artifact and change
#: a number the paper states.  A new row is requested with --models and
#: lands in a new artifact, whose count is then a new claim.
CANONICAL = (
    "EleutherAI/pythia-160m",
    "JackFram/llama-160m",
    "HuggingFaceTB/SmolLM-135M",
)

# The 90-degree rotation on one pair: J(x1, x2) = (-x2, x1).  RoPE's block is
# cos * I + sin * J, which is why the sine term carries this matrix.
_J2 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)


def qk_terms(
    w_q: np.ndarray, w_k: np.ndarray, freqs: np.ndarray
) -> dict[str, Any]:
    """Split ``W_Q^T R_delta W_K`` into a tail and per-pair rank-two terms.

    ``w_q`` and ``w_k`` are ``(d, h)``: the query and key projections of one
    head, with the head width first and the content width second.  ``freqs``
    holds the ``n`` inverse frequencies of the rotary pairs.  The rotary width
    is ``2 n`` and the pairs are ``(k, k + n)``, matching
    ``experiments.pair_terms``.

    The bilinear form lives on content space and is ``h x h``; the rank bound
    is about the head width, because ``P_k W_Q`` keeps two rows.
    """
    w_q = np.asarray(w_q, dtype=np.float64)
    w_k = np.asarray(w_k, dtype=np.float64)
    freqs = np.asarray(freqs, dtype=np.float64).reshape(-1)
    if w_q.ndim != 2 or w_q.shape != w_k.shape:
        raise ValueError(
            f"w_q and w_k must be 2-D and equal, got {w_q.shape} and {w_k.shape}"
        )
    out_dim, dim = (int(size) for size in w_q.shape)
    n_pairs = int(freqs.size)
    rope_dim = 2 * n_pairs
    if rope_dim > out_dim:
        raise ValueError(
            f"rotary width {rope_dim} exceeds the head width {out_dim}"
        )
    if n_pairs and not np.all(freqs > 0):
        raise ValueError("inverse frequencies must be positive")

    cos_terms = np.empty((n_pairs, dim, dim), dtype=np.float64)
    sin_terms = np.empty((n_pairs, dim, dim), dtype=np.float64)
    for k in range(n_pairs):
        rows = (k, k + n_pairs)
        q_pair = w_q[list(rows)]
        k_pair = w_k[list(rows)]
        cos_terms[k] = q_pair.T @ k_pair
        sin_terms[k] = q_pair.T @ (_J2 @ k_pair)

    return {
        "tail": w_q[rope_dim:].T @ w_k[rope_dim:],
        "cos": cos_terms,
        "sin": sin_terms,
        "freqs": freqs.copy(),
        "dim": dim,
        "out_dim": out_dim,
        "rope_dim": rope_dim,
    }


def qk_form(terms: dict[str, Any], delta: float) -> np.ndarray:
    """Rebuild ``W_Q^T R_delta W_K`` from :func:`qk_terms` output."""
    out = terms["tail"].copy()
    for k, theta in enumerate(terms["freqs"]):
        phi = float(delta) * float(theta)
        out += math.cos(phi) * terms["cos"][k] + math.sin(phi) * terms["sin"][k]
    return out


def rotation_matrix(dim: int, freqs: np.ndarray, delta: float) -> np.ndarray:
    """The block-diagonal RoPE rotation ``R_delta`` used by the identity."""
    freqs = np.asarray(freqs, dtype=np.float64).reshape(-1)
    n_pairs = int(freqs.size)
    rope_dim = 2 * n_pairs
    if rope_dim > dim:
        raise ValueError(f"rotary width {rope_dim} exceeds the head width {dim}")
    out = np.eye(dim, dtype=np.float64)
    for k, theta in enumerate(freqs):
        phi = float(delta) * float(theta)
        c, s = math.cos(phi), math.sin(phi)
        out[k, k] = c
        out[k, k + n_pairs] = -s
        out[k + n_pairs, k] = s
        out[k + n_pairs, k + n_pairs] = c
    return out


def score_from_terms(
    terms: dict[str, Any], q: np.ndarray, k: np.ndarray, delta: float
) -> float:
    """Score ``q^T R_delta k`` from the matrix terms, without forming ``R``."""
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    k = np.asarray(k, dtype=np.float64).reshape(-1)
    return float(q @ qk_form(terms, delta) @ k)


def evaluation_matrix(freqs: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    """Columns ``[1, cos(theta_k d), sin(theta_k d)]`` for every distance ``d``."""
    freqs = np.asarray(freqs, dtype=np.float64).reshape(-1)
    deltas = np.asarray(deltas, dtype=np.float64).reshape(-1)
    columns = [np.ones(deltas.size, dtype=np.float64)]
    for theta in freqs:
        columns.append(np.cos(theta * deltas))
        columns.append(np.sin(theta * deltas))
    return np.stack(columns, axis=1)


def frequency_support(terms: dict[str, Any], tol: float = 1e-12) -> list[int]:
    """Indices of pairs whose two coefficient matrices are not both zero."""
    out: list[int] = []
    for k in range(int(terms["freqs"].size)):
        scale = max(
            float(np.abs(terms["cos"][k]).max()),
            float(np.abs(terms["sin"][k]).max()),
        )
        if scale > tol:
            out.append(k)
    return out


def sampling_diagnosis(freqs: np.ndarray, deltas: np.ndarray) -> dict[str, Any]:
    """Rank and kernel of evaluation on the trigonometric-polynomial space.

    ``dof`` is ``2 n + 1``.  When the number of distinct distances is below it,
    the evaluation map has a nontrivial kernel; the returned ``null_profile``
    values are the profile on the measured grid (they vanish) and on a dense
    off-grid set (they do not, unless the coefficients are zero).
    """
    freqs = np.asarray(freqs, dtype=np.float64).reshape(-1)
    deltas = np.asarray(deltas, dtype=np.float64).reshape(-1)
    if np.unique(deltas).size != deltas.size:
        raise ValueError("distances must be distinct")
    dof = 2 * int(freqs.size) + 1
    matrix = evaluation_matrix(freqs, deltas)
    rank = int(np.linalg.matrix_rank(matrix))
    out: dict[str, Any] = {
        "n_pairs": int(freqs.size),
        "dof": dof,
        "n_distances": int(deltas.size),
        "rank": rank,
        "injective": rank == dof,
    }
    if rank < dof:
        _, _, vt = np.linalg.svd(matrix)
        coeff = vt[-1]
        on_grid = matrix @ coeff
        dense = np.linspace(float(deltas.min()), float(deltas.max()), 4096)
        off_grid = evaluation_matrix(freqs, dense) @ coeff
        out["null_profile"] = {
            "max_abs_on_grid": float(np.abs(on_grid).max()),
            "max_abs_off_grid": float(np.abs(off_grid).max()),
            "coefficient_norm": float(np.linalg.norm(coeff)),
        }
    return out


def qk_factors(
    w_q: np.ndarray, w_k: np.ndarray, freqs: np.ndarray
) -> dict[str, Any]:
    """Memory-lean form of :func:`qk_terms`.

    Instead of materialising the ``dim x dim`` matrices, keep the two rows of
    each projection that a pair uses.  ``C_k = Q_k^T K_k`` with ``Q_k, K_k`` of
    shape ``(2, dim)``, so the rank bound is visible in the shape and the score
    never needs the product.
    """
    w_q = np.asarray(w_q, dtype=np.float64)
    w_k = np.asarray(w_k, dtype=np.float64)
    freqs = np.asarray(freqs, dtype=np.float64).reshape(-1)
    if w_q.ndim != 2 or w_q.shape != w_k.shape:
        raise ValueError(
            f"w_q and w_k must be 2-D and equal, got {w_q.shape} and {w_k.shape}"
        )
    out_dim, dim = (int(size) for size in w_q.shape)
    n_pairs = int(freqs.size)
    rope_dim = 2 * n_pairs
    if rope_dim > out_dim:
        raise ValueError(
            f"rotary width {rope_dim} exceeds the head width {out_dim}"
        )

    cos_q = np.empty((n_pairs, 2, dim), dtype=np.float64)
    cos_k = np.empty((n_pairs, 2, dim), dtype=np.float64)
    sin_q = np.empty((n_pairs, 2, dim), dtype=np.float64)
    sin_k = np.empty((n_pairs, 2, dim), dtype=np.float64)
    for k in range(n_pairs):
        rows = (k, k + n_pairs)
        cos_q[k] = w_q[list(rows)]
        cos_k[k] = w_k[list(rows)]
        sin_q[k] = cos_q[k]
        sin_k[k] = _J2 @ cos_k[k]

    return {
        "cos_q": cos_q,
        "cos_k": cos_k,
        "sin_q": sin_q,
        "sin_k": sin_k,
        "tail_q": w_q[rope_dim:],
        "tail_k": w_k[rope_dim:],
        "freqs": freqs.copy(),
        "dim": dim,
        "out_dim": out_dim,
        "rope_dim": rope_dim,
    }


def score_from_factors(
    factors: dict[str, Any], x: np.ndarray, y: np.ndarray, delta: float
) -> float:
    """Score from :func:`qk_factors` output, without forming any matrix."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    out = float((factors["tail_q"] @ x) @ (factors["tail_k"] @ y))
    for k, theta in enumerate(factors["freqs"]):
        phi = float(delta) * float(theta)
        out += math.cos(phi) * float(
            (factors["cos_q"][k] @ x) @ (factors["cos_k"][k] @ y)
        )
        out += math.sin(phi) * float(
            (factors["sin_q"][k] @ x) @ (factors["sin_k"][k] @ y)
        )
    return out


def pair_rank(factors: dict[str, Any], k: int, which: str = "cos") -> int:
    """Rank of one pair's coefficient matrix, from its ``2 x 2`` Gram matrix.

    ``rank(Q_k^T K_k) = rank(K_k Q_k^T)`` because the two products have the
    same nonzero eigenvalues.  The right-hand side is ``2 x 2``.
    """
    if which not in {"cos", "sin"}:
        raise ValueError("which must be 'cos' or 'sin'")
    q = factors[f"{which}_q"][k]
    kk = factors[f"{which}_k"][k]
    return int(np.linalg.matrix_rank(kk @ q.T))


def tail_rank(factors: dict[str, Any]) -> int:
    """Rank bound for the tail, from the two tail blocks."""
    if factors["tail_q"].shape[0] == 0:
        return 0
    return int(
        min(
            np.linalg.matrix_rank(factors["tail_q"]),
            np.linalg.matrix_rank(factors["tail_k"]),
        )
    )


def _layer_keys(names: list[str]) -> tuple[str, list[int]]:
    """Find the projection layout: unfused ``q_proj`` or fused ``query_key_value``."""
    if any(name.endswith("self_attn.q_proj.weight") for name in names):
        layers = sorted(
            {
                int(name.split(".layers.")[1].split(".")[0])
                for name in names
                if name.endswith("self_attn.q_proj.weight")
            }
        )
        return "unfused", layers
    if any(name.endswith("attention.query_key_value.weight") for name in names):
        layers = sorted(
            {
                int(name.split(".layers.")[1].split(".")[0])
                for name in names
                if name.endswith("attention.query_key_value.weight")
            }
        )
        return "fused", layers
    raise ValueError("no q_proj or query_key_value weights found")


def _read_projections(
    handle: Any, layout: str, layer: int, n_heads: int, n_kv_heads: int, head_dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return query ``(n_heads * head_dim, d)`` and key ``(n_kv * head_dim, d)``."""
    if layout == "unfused":
        q = np.asarray(handle.get_tensor(f"model.layers.{layer}.self_attn.q_proj.weight"))
        k = np.asarray(handle.get_tensor(f"model.layers.{layer}.self_attn.k_proj.weight"))
    else:
        fused = np.asarray(
            handle.get_tensor(f"gpt_neox.layers.{layer}.attention.query_key_value.weight")
        )
        q_width = n_heads * head_dim
        k_width = n_kv_heads * head_dim
        q = fused[:q_width]
        k = fused[q_width : q_width + k_width]
    if q.shape[0] != n_heads * head_dim:
        raise ValueError(
            f"layer {layer}: query has {q.shape[0]} rows, expected {n_heads * head_dim}"
        )
    if k.shape[0] != n_kv_heads * head_dim:
        raise ValueError(
            f"layer {layer}: key has {k.shape[0]} rows, expected "
            f"{n_kv_heads * head_dim}"
        )
    return q, k


def _snapshot_dir(repo_id: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=repo_id, filename="model.safetensors", revision=revision)
    return Path(path)


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                args, check=True, capture_output=True, text=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(run("git", "status", "--porcelain")),
    }


def select_models(
    registry: dict[str, Any],
    model_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """The flat checkpoints this artifact covers.

    The default is :data:`CANONICAL`, the three checkpoints the paper's count is
    stated on.  Registry status is deliberately not consulted: a promotion would
    otherwise change a committed artifact behind the paper's back.  An explicit
    ``model_ids`` request names extra rows --- that is how a checkpoint is
    measured before it joins the canonical set --- but it never bypasses the
    adapter check: the decomposition reads ``q_proj``/``k_proj`` weights
    directly, and a nested text tower or a fused QKV layout is a different
    measurement, not a slower one.
    """
    entries = {entry["id"]: entry for entry in registry["models"]}
    wanted = tuple(CANONICAL if model_ids is None else model_ids)
    if not wanted:
        raise ValueError("no checkpoints selected")
    duplicates = sorted({mid for mid in wanted if wanted.count(mid) > 1})
    if duplicates:
        raise ValueError(f"duplicate checkpoint ids: {duplicates}")
    missing = [mid for mid in wanted if mid not in entries]
    if missing:
        raise ValueError(f"registry has no entry for {sorted(missing)}")
    not_flat = [mid for mid in wanted if entries[mid].get("adapter") != "flat"]
    if not_flat:
        raise ValueError(
            f"{sorted(not_flat)} are not flat checkpoints; the decomposition "
            "reads q_proj/k_proj weights and cannot measure a nested or fused "
            "projection"
        )
    return [entries[mid] for mid in wanted]


def measure(
    registry_path: str | Path = "configs/models.json",
    deltas: tuple[int, ...] = (1, 7, 64, 512),
    seed: int = 20261128,
    model_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Check the identity and the rank bound on the pinned checkpoints."""
    from safetensors import safe_open

    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    models = select_models(registry, model_ids)

    rows = []
    for entry in models:
        expected = entry["expected"]
        head_dim = int(
            expected.get("head_dim")
            or expected["hidden_size"] // expected["num_attention_heads"]
        )
        n_heads = int(expected["num_attention_heads"])
        n_kv_heads = int(expected.get("num_key_value_heads") or n_heads)
        if n_heads % n_kv_heads:
            raise ValueError(
                f"{entry['id']}: {n_heads} query heads do not tile {n_kv_heads} key heads"
            )
        group = n_heads // n_kv_heads
        rope_dim = int(head_dim * float(expected["partial_rotary_factor"]))
        freqs = inv_freq(rope_dim, float(expected["rope_theta"]))
        path = _snapshot_dir(entry["id"], entry["revision"])

        max_residual = 0.0
        max_rank_cos = 0
        max_rank_sin = 0
        max_rank_tail = 0
        rank_two = 0
        support_union: set[int] = set()
        n_layers = 0
        n_heads_done = 0

        with safe_open(str(path), framework="numpy") as handle:
            layout, layers = _layer_keys(list(handle.keys()))
            rng = np.random.default_rng(seed)
            for layer in layers:
                q_all, k_all = _read_projections(
                    handle, layout, layer, n_heads, n_kv_heads, head_dim
                )
                n_layers += 1
                for head in range(n_heads):
                    rows_slice = slice(head * head_dim, (head + 1) * head_dim)
                    kv = head // group
                    kv_slice = slice(kv * head_dim, (kv + 1) * head_dim)
                    w_q_head = q_all[rows_slice]
                    w_k_head = k_all[kv_slice]
                    factors = qk_factors(w_q_head, w_k_head, freqs)
                    content = factors["dim"]
                    x = rng.standard_normal(content)
                    y = rng.standard_normal(content)
                    q_hat, k_hat = w_q_head @ x, w_k_head @ y
                    for delta in deltas:
                        got = score_from_factors(factors, x, y, float(delta))
                        want = float(
                            q_hat @ (rotation_matrix(head_dim, freqs, float(delta)) @ k_hat)
                        )
                        max_residual = max(max_residual, abs(got - want))
                    for i in range(freqs.size):
                        max_rank_cos = max(max_rank_cos, pair_rank(factors, i, "cos"))
                        max_rank_sin = max(max_rank_sin, pair_rank(factors, i, "sin"))
                        if (
                            pair_rank(factors, i, "cos") == 2
                            and pair_rank(factors, i, "sin") == 2
                        ):
                            rank_two += 1
                    max_rank_tail = max(max_rank_tail, tail_rank(factors))
                    support_union.update(
                        i
                        for i in range(freqs.size)
                        if pair_rank(factors, i, "cos") > 0
                        or pair_rank(factors, i, "sin") > 0
                    )
                    n_heads_done += 1

        rows.append(
            {
                "id": entry["id"],
                "revision": entry["revision"],
                "layout": layout,
                "layers": n_layers,
                "heads": n_heads_done,
                "head_dim": head_dim,
                "rope_dim": rope_dim,
                "n_pairs": int(freqs.size),
                "dof": 2 * int(freqs.size) + 1,
                "max_reconstruction_residual": max_residual,
                "max_rank_cos": max_rank_cos,
                "max_rank_sin": max_rank_sin,
                "max_rank_tail": max_rank_tail,
                "full_rank_pairs": rank_two,
                "supported_pairs": sorted(support_union),
                "sampling": sampling_diagnosis(freqs, np.asarray(deltas)),
            }
        )

    return {
        "schema": SCHEMA,
        "generated_by": "rope_attribution.qk_decomposition.measure",
        "git": _git_state(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": seed,
        "deltas": list(deltas),
        "identity": (
            "W_Q^T R_delta W_K = C_tail + sum_k [cos(delta theta_k) C_k "
            "+ sin(delta theta_k) S_k]"
        ),
        "rank_bound": "rank(C_k) <= 2, rank(S_k) <= 2, rank(C_tail) <= d - 2n",
        "models": rows,
    }


def write_results(payload: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="configs/models.json")
    parser.add_argument("--out", default="results/qk_decomposition.json")
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="explicit checkpoint ids; default is the three canonical ones",
    )
    args = parser.parse_args(argv)

    payload = measure(args.registry, seed=args.seed, model_ids=args.models)
    path = write_results(payload, args.out)
    for row in payload["models"]:
        print(
            f"{row['id']}: {row['layers']} layers, {row['heads']} heads, "
            f"residual {row['max_reconstruction_residual']:.2e}, "
            f"rank cos/sin {row['max_rank_cos']}/{row['max_rank_sin']}, "
            f"tail rank {row['max_rank_tail']}"
        )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
