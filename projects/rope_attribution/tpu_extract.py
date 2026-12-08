"""Extract per-layer Q/K vectors on a TPU (or CPU) and measure them later.

Why extraction is a separate step
---------------------------------
The campaign's measurement functions need the unrotated ``q``/``k`` projections
and a frequency ladder.  They do not need the model.  Splitting capture from
measurement buys three things that matter at 8B:

* the model is loaded once on the device that can hold it, and the CPU only ever
  sees a few hundred megabytes of float32 vectors;
* capture is resumable at layer granularity, so a preempted TPU worker loses one
  layer, not the run;
* the manifest records the exact prompt hashes, revision, dtype and ladder, so a
  measurement from extracted arrays has the same provenance as one from a live
  checkpoint.

What is stored
--------------
One ``.npz`` per (prompt, layer) with ``q`` and ``k`` shaped
``(n_heads, n_tokens, head_dim)`` in float32, post-QK-norm and pre-RoPE.  That is
the frame the window law is stated in.  The manifest carries the per-layer
frequency ladder, so a Gemma 3 extraction keeps its two bases.

XLA
---
``torch_xla`` is optional.  Without it the same code runs on CPU, which is how
the test suite exercises capture, resume and the extracted loader.  With it,
``device="xla"`` moves the model, each layer's ``.cpu()`` copy ends its graph
segment, ``xm.mark_step()`` closes the prompt, and ``--shard fsdp`` marks every
parameter's first dimension on a 1D mesh.  ``--shard tp`` is deliberately not implemented: tensor parallelism needs
a different spec per projection (column for q/k/v, row for o), and guessing it
would produce wrong numbers rather than a slow run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from rope_attribution import real_model as RM

# Kept as a module attribute because the ladder test monkeypatches it: a
# regression that rebuilds the ladder from (dim, theta) must be detectable.
from rope_attribution.rope import inv_freq  # noqa: F401

__all__ = [
    "SCHEMA",
    "CHUNK_SCHEMA",
    "backend_info",
    "sharding_spec",
    "apply_sharding",
    "extract",
    "extract_from_loaded",
    "extracted_loaded",
    "read_manifest",
    "load_chunk",
    "write_chunk",
    "main",
]

SCHEMA = "rope_attribution/tpu_extract/v1"
CHUNK_SCHEMA = "rope_attribution/tpu_extract_chunk/v1"

# Everything that decides what a stored chunk *means*.  A chunk is only
# reusable while all of these agree with the new run: the same checkpoint and
# head geometry, the same token budget, and the same ladder the measurement will
# divide by.  ``test_resume_refuses_a_different_token_budget`` and
# ``test_resume_refuses_a_changed_ladder`` pin the two that a naive resume key
# misses.
_RESUME_KEYS = (
    "model_id",
    "revision",
    "n_layers",
    "n_heads",
    "head_dim",
    "max_tokens",
    "qk_norm",
    "freqs_by_layer",
    "dtype",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def backend_info() -> dict:
    """Whether ``torch_xla`` is importable, and the device it exposes."""
    info: dict[str, Any] = {
        "backend": "cpu",
        "torch_xla": "absent",
        "world_size": 1,
        "device": "cpu",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
    except Exception as exc:  # pragma: no cover - depends on the TPU image
        info["torch_xla_error"] = type(exc).__name__
        return info
    info["torch_xla"] = str(getattr(torch_xla, "__version__", "unknown"))
    info["device"] = str(xm.xla_device())
    info["world_size"] = int(xm.xrt_world_size())
    info["backend"] = "xla"
    return info


def sharding_spec(param: Any, mode: str) -> tuple[Any, ...]:
    """The ``mark_sharding`` spec for one parameter, without touching XLA.

    ``fsdp`` shards the first dimension of every tensor with at least one
    dimension.  That is the layout FSDP uses for inference weights and it is
    correct for every parameter shape in these models; it is not free, because
    each sharded matmul needs an all-gather.  ``tp`` is refused for the reason
    in the module docstring.
    """
    dims = int(getattr(param, "dim", lambda: 0)())
    if mode == "none":
        return tuple(None for _ in range(dims))
    if mode == "fsdp":
        if dims == 0:
            return ()
        return ("x",) + tuple(None for _ in range(dims - 1))
    if mode == "tp":
        raise NotImplementedError(
            "tensor parallelism needs a per-projection spec (column for q/k/v, "
            "row for o); use 'fsdp' or 'none'"
        )
    raise ValueError(f"shard mode {mode!r} is not one of none, fsdp, tp")


def apply_sharding(model: Any, mode: str = "none") -> dict:
    """Mark parameter sharding on a 1D XLA mesh; a no-op on CPU.

    Returns a small record for the manifest.  The function imports ``torch_xla``
    only when the mode is not ``none``, so the CPU test path never needs it.
    """
    if mode == "none":
        return {"mode": "none", "marked": 0, "mesh": None}
    try:
        import torch_xla.core.xla_model as xm
        from torch_xla.distributed.spmd import get_1d_mesh
    except Exception as exc:  # pragma: no cover - depends on the TPU image
        raise RuntimeError(
            f"shard mode {mode!r} needs torch_xla with SPMD support"
        ) from exc
    world = int(xm.xrt_world_size())
    if world < 2:
        return {"mode": mode, "marked": 0, "mesh": None, "note": "single device"}
    mesh = get_1d_mesh("x")
    marked = 0
    for _, param in model.named_parameters():
        xm.mark_sharding(param, mesh, sharding_spec(param, mode))
        marked += 1
    return {"mode": mode, "marked": marked, "mesh": f"1d x{world}"}


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_npz(path: Path, q: np.ndarray, k: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            schema=np.asarray(CHUNK_SCHEMA),
            q=q.astype(np.float32),
            k=k.astype(np.float32),
        )
    os.replace(temporary, path)
    return sha256_file(path)


def write_chunk(
    out: str | Path, prompt: int, layer: int, q: np.ndarray, k: np.ndarray
) -> dict:
    """Write one ``(prompt, layer)`` chunk atomically and return its row.

    The caller owns the manifest: this writes the file and describes it, so the
    single-process extractor and a pipeline stage append the same row shape.
    ``q`` and ``k`` are float32 ``(n_heads, n_tokens, head_dim)``; the row's
    ``path`` is relative to ``out`` and POSIX-style so it survives a merge.
    """
    out = Path(out)
    path = out / "chunks" / f"prompt-{int(prompt):02d}" / f"layer-{int(layer):03d}.npz"
    digest = _atomic_npz(path, q, k)
    return {
        "prompt": int(prompt),
        "layer": int(layer),
        "path": path.relative_to(out).as_posix(),
        "sha256": digest,
        "q_shape": list(np.shape(q)),
        "k_shape": list(np.shape(k)),
        "n_tokens": int(q.shape[1]),
    }


def _prompt_rows(prompts: Sequence[str]) -> list[dict]:
    return [
        {
            "index": i,
            "sha256": _sha256_bytes(text.encode("utf-8")),
            "n_chars": len(text),
        }
        for i, text in enumerate(prompts)
    ]


def _resolve_layers(layers: Sequence[int] | None, n_layers: int) -> list[int]:
    if layers is None:
        return list(range(n_layers))
    chosen = sorted({int(layer) for layer in layers})
    if not chosen:
        raise ValueError("layers is empty")
    if chosen[0] < 0 or chosen[-1] >= n_layers:
        raise ValueError(f"layers {chosen} outside 0..{n_layers - 1}")
    return chosen


def _expected_manifest(
    loaded: RM.Loaded,
    prompts: Sequence[str],
    max_tokens: int,
    *,
    prompt_sha256: Sequence[str] | None = None,
) -> dict:
    """Geometry and provenance a run binds itself to, read from ``loaded``.

    A stage only holds its own attention modules, so the advertised layer count
    comes from the config, not from ``attns``.  Both gates run before any
    geometry is read: a missing rotary or a ladder whose declared geometry
    disagrees with the live buffer must refuse the run before capture.
    ``prompt_sha256`` lets the pipeline pass the parent's prompt hashes when it
    no longer has the prompt text.
    """
    rot = RM.find_rotary(loaded.model)
    if rot is None:
        raise RuntimeError(f"{loaded.model_id}: no rotary module")
    cfgv = RM.validate_config(loaded.model)
    if cfgv.get("config_matches_checkpoint") is not True:
        raise RuntimeError(
            f"{loaded.model_id}: rotary ladder does not match the checkpoint"
        )
    attns = RM.attention_modules(loaded.model)
    if not attns:
        raise RuntimeError(f"{loaded.model_id}: no attention modules")
    hd = RM.head_dim_of(attns[0], loaded.model.config)
    nh = RM.n_heads_of(attns[0], loaded.model.config)
    n_kv = None
    k_proj = getattr(attns[0], "k_proj", None)
    if k_proj is not None and getattr(k_proj, "weight", None) is not None:
        n_kv = int(k_proj.weight.shape[0] // hd)
    n_layers = int(getattr(loaded.model.config, "num_hidden_layers", len(attns)))
    freqs = RM.layer_frequencies(loaded.model, hd)
    if freqs is None:
        if not hasattr(rot, "inv_freq"):
            raise RuntimeError(f"{loaded.model_id}: rotary module has no ladder")
        ladder = RM._as_numpy(rot.inv_freq)
        freqs = np.tile(ladder, (n_layers, 1))
    hashes = (
        list(prompt_sha256)
        if prompt_sha256 is not None
        else [row["sha256"] for row in _prompt_rows(prompts)]
    )
    model_type = str(getattr(loaded.model.config, "model_type", ""))
    return {
        "model_id": loaded.model_id,
        "revision": loaded.revision,
        "adapter": "gemma3" if model_type in ("gemma3", "gemma3_text") else "flat",
        "model_type": model_type,
        "n_layers": n_layers,
        "n_heads": nh,
        "n_kv_heads": n_kv,
        "head_dim": hd,
        "rope_dim": int(cfgv["rope_dim"]),
        "qk_norm": bool(
            any(hasattr(attn, "q_norm") or hasattr(attn, "k_norm") for attn in attns)
        ),
        "rope_theta": cfgv["rope_theta_declared"],
        "rope_parameters": dict(getattr(loaded.model.config, "rope_parameters", {}) or {}),
        "layer_types": list(getattr(loaded.model.config, "layer_types", None) or []) or None,
        "freqs_by_layer": [[float(v) for v in row] for row in freqs],
        "prompt_sha256": hashes,
        "max_tokens": int(max_tokens),
    }


def extract_from_loaded(
    loaded: RM.Loaded,
    prompts: Sequence[str],
    out: str | Path,
    *,
    max_tokens: int = 512,
    layers: Sequence[int] | None = None,
    resume: bool = True,
    shard: str = "none",
    backend: str | None = None,
) -> dict:
    """Capture ``q``/``k`` per layer for every prompt into ``out``.

    The return value is the manifest, also written to ``out/manifest.json``.
    ``layers`` defaults to every layer; ``resume`` reuses a chunk whose recorded
    hash still matches the file on disk.
    """
    torch = RM._require_torch()
    out = Path(out)
    expected = _expected_manifest(loaded, prompts, max_tokens)
    chosen = _resolve_layers(layers, expected["n_layers"])
    info = backend_info()
    used_backend = backend or info["backend"]
    dtype = str(next(loaded.model.parameters()).dtype).removeprefix("torch.")

    manifest_path = out / "manifest.json"
    manifest: dict
    if resume and manifest_path.exists():
        previous = read_manifest(manifest_path)
        current = {**expected, "dtype": dtype}
        for key in _RESUME_KEYS:
            if previous.get(key) != current.get(key):
                raise RuntimeError(
                    f"{out}: existing manifest has {key}={previous.get(key)!r}, "
                    f"this extraction has {current.get(key)!r}"
                )
        if previous.get("prompt_sha256") != expected["prompt_sha256"]:
            raise RuntimeError(
                f"{out}: prompts changed; a resumable extraction must use the "
                "same prompt list"
            )
        manifest = previous
    else:
        manifest = {
            "schema": SCHEMA,
            "created_utc": _utc_now(),
            "completed_utc": None,
            "complete": False,
            "backend": used_backend,
            "backend_info": info,
            "dtype": dtype,
            "world_size": int(info["world_size"]),
            "sharding": {"mode": shard, "marked": 0, "mesh": None},
            "prompts": _prompt_rows(prompts),
            "chunks": [],
            "expected_layers": chosen,
            **expected,
        }
    manifest["updated_utc"] = _utc_now()
    manifest["expected_layers"] = chosen
    if shard != "none":
        manifest["sharding"] = apply_sharding(loaded.model, shard)
    _atomic_json(manifest, manifest_path)

    done = {
        (int(chunk["prompt"]), int(chunk["layer"]))
        for chunk in manifest.get("chunks", [])
        if Path(out / chunk["path"]).exists()
        and sha256_file(out / chunk["path"]) == chunk.get("sha256")
    }
    model = loaded.model
    attns = RM.attention_modules(model)
    device = next(model.parameters()).device

    for p_index, text in enumerate(prompts):
        ids = loaded.tokenizer(text, return_tensors="pt")["input_ids"]
        if ids.shape[1] > max_tokens:
            ids = ids[:, :max_tokens]
        ids = ids.to(device)

        pending = [layer for layer in chosen if (p_index, layer) not in done]
        if not pending:
            continue

        def writer(layer: int, attn: Any, x: Any, p_index: int = p_index) -> None:
            q, k = RM._qkv_projector(attn)(x)
            q_np, k_np = RM.head_arrays(
                q, k, int(expected["head_dim"]), int(expected["n_heads"])
            )
            row = write_chunk(out, p_index, layer, q_np, k_np)
            manifest["chunks"] = [
                chunk
                for chunk in manifest.get("chunks", [])
                if not (
                    int(chunk["prompt"]) == p_index and int(chunk["layer"]) == layer
                )
            ]
            manifest["chunks"].append(row)
            manifest["updated_utc"] = _utc_now()
            _atomic_json(manifest, manifest_path)

        handles = []
        try:
            for layer in pending:
                def hook(module, args, kwargs, layer=layer):
                    x = args[0] if args else kwargs["hidden_states"]
                    writer(layer, module, x)
                    return

                handles.append(
                    attns[layer].register_forward_pre_hook(hook, with_kwargs=True)
                )
            with torch.no_grad():
                model(input_ids=ids, use_cache=False)
            if used_backend == "xla":  # pragma: no cover - requires torch_xla
                import torch_xla.core.xla_model as xm

                xm.mark_step()
        finally:
            for handle in handles:
                handle.remove()

    manifest["chunks"] = sorted(
        manifest.get("chunks", []), key=lambda row: (row["prompt"], row["layer"])
    )
    manifest["complete"] = all(
        (p, layer) in {
            (int(row["prompt"]), int(row["layer"])) for row in manifest["chunks"]
        }
        for p in range(len(prompts))
        for layer in chosen
    )
    manifest["completed_utc"] = _utc_now() if manifest["complete"] else None
    _atomic_json(manifest, manifest_path)
    return manifest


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
) -> dict:
    """Load ``model_id`` once and call :func:`extract_from_loaded`."""
    info = backend_info()
    if device == "auto":
        device = "xla" if info["backend"] == "xla" else "cpu"
    if adapter == "auto":
        try:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(
                model_id, **({"revision": revision} if revision else {})
            )
            adapter = (
                "gemma3"
                if str(getattr(cfg, "model_type", "")) in ("gemma3", "gemma3_text")
                else "flat"
            )
        except Exception:
            adapter = "flat"
    if adapter == "gemma3":
        from rope_attribution import gemma3 as G3

        loaded = G3.load_gemma3(
            model_id, revision=revision, dtype=dtype, device=device
        )
    else:
        loaded = RM.load_model(
            model_id, revision=revision, dtype=dtype, device=device
        )
    return extract_from_loaded(
        loaded,
        prompts,
        out,
        max_tokens=max_tokens,
        layers=layers,
        resume=resume,
        shard=shard,
        backend=info["backend"] if device == "cpu" else "xla",
    )


def read_manifest(path: str | Path) -> dict:
    """Read and minimally validate an extraction manifest."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            f"{path}: expected a JSON object, got {type(data).__name__}"
        )
    if data.get("schema") != SCHEMA:
        raise ValueError(
            f"{path}: schema is {data.get('schema')!r}, expected {SCHEMA!r}"
        )
    required = (
        "model_id",
        "n_layers",
        "n_heads",
        "head_dim",
        "freqs_by_layer",
        "prompts",
        "chunks",
    )
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"{path}: manifest is missing {missing}")
    return data


def load_chunk(manifest: dict, prompt: int, layer: int, *, root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Read one chunk, verifying its hash against the manifest."""
    row = next(
        (
            chunk
            for chunk in manifest["chunks"]
            if int(chunk["prompt"]) == int(prompt) and int(chunk["layer"]) == int(layer)
        ),
        None,
    )
    if row is None:
        raise KeyError(f"no chunk for prompt {prompt}, layer {layer}")
    base = Path(root) if root is not None else Path(".")
    path = base / row["path"]
    if sha256_file(path) != row["sha256"]:
        raise RuntimeError(f"{path}: hash does not match the manifest")
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["q"]), np.asarray(data["k"])


class _FlatRotaryEmbedding:
    """A flat ladder with the attribute ``find_rotary`` looks for."""

    def __init__(self, values: np.ndarray, theta: float) -> None:
        torch = RM._require_torch()
        self.inv_freq = torch.from_numpy(np.asarray(values, dtype=np.float64)).to(
            torch.float32
        )
        self.theta = float(theta)


class _PerLayerRotaryEmbedding:
    """One buffer per layer type, matching Gemma 3's live module."""

    def __init__(self, layer_types: Sequence[str], freqs: np.ndarray) -> None:
        torch = RM._require_torch()
        self.layer_types = list(layer_types)
        for layer_type in self.layer_types:
            index = self.layer_types.index(layer_type)
            setattr(
                self,
                f"{layer_type}_inv_freq",
                torch.from_numpy(np.asarray(freqs[index], dtype=np.float64)).to(
                    torch.float32
                ),
            )


class ExtractedModel:
    """The config/rotary shim an extracted manifest needs for validation.

    It intentionally has no forward pass: every number a measurement needs is
    already on disk.  ``named_modules`` exposes the rotary buffers so
    ``real_model.validate_config`` can run its usual comparison.
    """

    def __init__(self, manifest: dict) -> None:
        freqs = np.asarray(manifest["freqs_by_layer"], dtype=np.float64)
        layer_types = manifest.get("layer_types")
        rope_parameters = dict(manifest.get("rope_parameters") or {})
        per_type = bool(layer_types) and any(
            isinstance(value, dict) for value in rope_parameters.values()
        )
        if per_type:
            self.rotary_emb = _PerLayerRotaryEmbedding(layer_types, freqs)
            rope = rope_parameters
        else:
            theta = manifest.get("rope_theta")
            if theta is None:
                theta = 10_000.0
            self.rotary_emb = _FlatRotaryEmbedding(freqs[0], float(theta))
            # A partial-RoPE checkpoint (Pythia rotates a quarter of each head)
            # stores a shorter ladder than its head width.  The manifest records
            # ``rope_dim``, so the shim can state the fraction the checkpoint
            # actually rotates instead of assuming full RoPE; ``config_facts``
            # and ``validate_config`` both read this field, and a wrong fraction
            # makes the extracted row fail its registry check.
            head_dim = int(manifest["head_dim"])
            rope_dim = int(manifest.get("rope_dim") or head_dim)
            rope = {
                "rope_theta": float(theta),
                "partial_rotary_factor": (rope_dim / head_dim) if head_dim else 1.0,
                "rope_type": "default",
            }
        self.config = SimpleNamespace(
            model_type=str(manifest.get("model_type") or "extracted"),
            hidden_size=int(manifest["n_heads"]) * int(manifest["head_dim"]),
            num_hidden_layers=int(manifest["n_layers"]),
            num_attention_heads=int(manifest["n_heads"]),
            num_key_value_heads=int(manifest.get("n_kv_heads") or manifest["n_heads"]),
            head_dim=int(manifest["head_dim"]),
            max_position_embeddings=int(manifest.get("max_tokens") or 0),
            rope_parameters=rope,
            layer_types=layer_types,
            qk_norm=bool(manifest.get("qk_norm")),
            sliding_window=None,
        )

    def named_modules(self) -> Iterator[tuple[str, Any]]:
        yield "", self
        yield "rotary_emb", self.rotary_emb

    def parameters(self) -> Iterator[Any]:
        yield self.rotary_emb.inv_freq if hasattr(self.rotary_emb, "inv_freq") else None

    def eval(self) -> ExtractedModel:
        return self


def extracted_loaded(manifest_path: str | Path) -> RM.Loaded:
    """A ``Loaded`` whose ``collect`` reads chunks from an extraction."""
    path = Path(manifest_path)
    manifest = read_manifest(path)
    root = path.parent
    model = ExtractedModel(manifest)
    by_hash = {
        row["sha256"]: int(row["index"]) for row in manifest["prompts"]
    }
    n_layers = int(manifest["n_layers"])
    per_layer = bool(manifest.get("layer_types")) and any(
        isinstance(value, dict) for value in (manifest.get("rope_parameters") or {}).values()
    )
    freqs = np.asarray(manifest["freqs_by_layer"], dtype=np.float64) if per_layer else None

    def collect(text: str, max_tokens: int | None = None) -> RM.HeadVectors:
        digest = _sha256_bytes(text.encode("utf-8"))
        if digest not in by_hash:
            raise KeyError(
                "this text was not part of the extraction; re-run tpu_extract "
                "with the new prompt list"
            )
        prompt = by_hash[digest]
        qs, ks = [], []
        for layer in range(n_layers):
            q, k = load_chunk(manifest, prompt, layer, root=root)
            if max_tokens is not None and q.shape[1] > max_tokens:
                q, k = q[:, :max_tokens], k[:, :max_tokens]
            qs.append(q.astype(np.float64))
            ks.append(k.astype(np.float64))
        return RM.HeadVectors(
            q_hat=np.stack(qs, axis=0),
            k_hat=np.stack(ks, axis=0),
            head_dim=int(manifest["head_dim"]),
            n_layers=n_layers,
            n_heads=int(manifest["n_heads"]),
            n_kv_heads=manifest.get("n_kv_heads"),
            n_kv_groups=(
                int(manifest["n_heads"]) // int(manifest["n_kv_heads"])
                if manifest.get("n_kv_heads")
                else None
            ),
            qk_norm=bool(manifest.get("qk_norm")),
            freqs=freqs,
        )

    return RM.Loaded(
        model_id=str(manifest["model_id"]),
        model=model,
        tokenizer=None,
        revision=manifest.get("revision"),
        collect=collect,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--layers", default=None, help="comma-separated layer indices")
    parser.add_argument("--dtype", default="bfloat16", choices=sorted(("float32", "bfloat16", "float16")))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--adapter", default="auto", choices=("auto", "flat", "gemma3"))
    parser.add_argument("--shard", default="none", choices=("none", "fsdp", "tp"))
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="two layers, eight tokens, one prompt; proves the path before a big run",
    )
    args = parser.parse_args(argv)
    layers = (
        [int(v) for v in args.layers.split(",") if v.strip()]
        if args.layers
        else ([0, 1] if args.smoke else None)
    )
    prompts = RM.DEFAULT_PROMPTS[:1] if args.smoke else RM.DEFAULT_PROMPTS
    max_tokens = 8 if args.smoke else args.max_tokens
    manifest = extract(
        args.model,
        args.out,
        revision=args.revision,
        prompts=prompts,
        max_tokens=max_tokens,
        layers=layers,
        dtype=args.dtype,
        device=args.device,
        adapter=args.adapter,
        resume=not args.no_resume,
        shard=args.shard,
    )
    print(
        f"wrote {args.out / 'manifest.json'}: {len(manifest['chunks'])} chunks, "
        f"{manifest['n_layers']} layers, complete={manifest['complete']}"
    )
    if not manifest["complete"]:
        # A scheduler that only reads the exit code must not mistake a partial
        # extraction for a finished one: the chunks on disk are resumable, but
        # the manifest is not yet a measurement input.
        print(
            "incomplete extraction: re-run the same command to resume; the "
            "manifest is only a campaign input once complete=True",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
