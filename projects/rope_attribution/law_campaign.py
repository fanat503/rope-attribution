"""One command that turns a checkpoint into a pre-registered campaign artifact.

Why a runner exists
-------------------
Before this module the repository had four measurement scripts (``collapse``,
``usefulness``, ``attention_cost``, ``downstream``), each with its own CLI, its
own model list and its own JSON shape.  Running a new checkpoint meant four
invocations, four loads and four chances to forget a seed, a revision or a
prompt hash.  A number that cannot be traced to a pinned revision, a pinned
text and a pinned commit is not evidence; it is a rumour with decimal places.

This runner fixes the provenance once and reuses one loaded checkpoint across
the measurements.

The registry
------------
``configs/models.json`` is the pre-registration.  Every entry pins:

* ``id`` and ``revision`` -- the exact Hub commit, not ``main``;
* ``gated`` -- ``false``, ``"manual"`` or ``"auto"``, so a missing token is a
  known access step rather than a mysterious 401;
* ``expected`` -- the architecture facts the adapter is about to rely on
  (``head_dim``, head counts, ``rope_theta``, ``partial_rotary_factor``,
  ``qk_norm``, sliding window).  The runner compares the loaded config against
  them and refuses to measure when they disagree;
* ``adapter`` and ``status`` -- whether the code can measure this family today.

What the artifact contains
--------------------------
For each model: the provenance block, the registry checks, the full collapse
payload, the full usefulness payload, an optional softmax-decomposition payload,
and a small ``headline`` object for tables.  The headline is a convenience, not
a second source of truth: every number in it is copied from a payload that sits
next to it.

Failure is data
---------------
A model that cannot be loaded (gated, OOM, missing adapter) is recorded as an
``error`` entry and the campaign continues.  A campaign that stops at the first
401 hides the four models that would have run.  The process exits nonzero if any
requested model failed, so CI cannot mistake a partial artifact for a complete
one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rope_attribution import position_free_collapse as PC
from rope_attribution import real_model as RM
from rope_attribution import softmax_decomposition as SD
from rope_attribution import usefulness as U

__all__ = [
    "SCHEMA",
    "REGISTRY_SCHEMA",
    "REQUIRED_MODEL_FIELDS",
    "load_registry",
    "validate_registry",
    "git_state",
    "sha256_text",
    "sha256_file",
    "estimate_memory_bytes",
    "available_memory_bytes",
    "memory_guard",
    "config_facts",
    "check_expected",
    "provenance",
    "run_model",
    "run_campaign",
    "plan_campaign",
    "write_results",
    "main",
]

SCHEMA = "rope_attribution/law_campaign/v1"
REGISTRY_SCHEMA = "rope_attribution/model_registry/v1"

REQUIRED_MODEL_FIELDS = {
    "id",
    "revision",
    "role",
    "family",
    "params_m",
    "gated",
    "adapter",
    "hardware",
    "status",
    "expected",
}

# The only status values the runner understands.  A typo in a hand-edited
# registry must fail loudly rather than silently excluding a model.
STATUS_VALUES = {
    "baseline",
    "planned",
    "optional",
    "blocked-adapter",
    "blocked-gated",
    "blocked-checkpoint",
}
GATED_VALUES = {False, "manual", "auto"}


def load_registry(path: str | Path = "configs/models.json") -> dict:
    """Read and validate the pre-registered model list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_registry(data)
    return data


def validate_registry(data: dict) -> None:
    """Structural checks that do not need a model download."""
    if data.get("schema") != REGISTRY_SCHEMA:
        raise ValueError(
            f"registry schema is {data.get('schema')!r}, expected {REGISTRY_SCHEMA!r}"
        )
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("registry needs a non-empty 'models' list")
    seen: set[str] = set()
    for i, entry in enumerate(models):
        missing = REQUIRED_MODEL_FIELDS - set(entry)
        if missing:
            raise ValueError(
                f"model entry {i} ({entry.get('id', '?')}) is missing "
                f"{sorted(missing)}"
            )
        model_id = entry["id"]
        if not isinstance(model_id, str) or not model_id:
            raise ValueError(f"model entry {i} has an empty id")
        if model_id in seen:
            raise ValueError(f"duplicate model id {model_id!r}")
        seen.add(model_id)
        revision = entry["revision"]
        if not isinstance(revision, str) or not revision:
            raise ValueError(f"{model_id}: revision must be a non-empty string")
        if revision != "local" and not (
            len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
        ):
            raise ValueError(
                f"{model_id}: revision {revision!r} is not a 40-hex commit and "
                "is not the sentinel 'local'"
            )
        if entry["gated"] not in GATED_VALUES:
            raise ValueError(f"{model_id}: gated must be false, 'manual' or 'auto'")
        if entry["status"] not in STATUS_VALUES:
            raise ValueError(
                f"{model_id}: status {entry['status']!r} is not one of "
                f"{sorted(STATUS_VALUES)}"
            )
        if not isinstance(entry["expected"], dict) or not entry["expected"]:
            raise ValueError(f"{model_id}: expected must be a non-empty object")


def git_state() -> dict:
    """Commit and dirty flag, or nulls when git is unavailable."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def sha256_text(text: str) -> str:
    """Stable hash of the exact text a checkpoint sees."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Hash a checkpoint file without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}


def estimate_memory_bytes(entry: dict, dtype: str) -> int:
    """A conservative upper bound for loading one checkpoint.

    Weights are ``params * bytes``.  The factor 1.25 covers the transient
    activations and the tokenizer/optimizer-free load path; it is deliberately
    crude, because the guard's job is to refuse an obviously impossible load,
    not to predict the allocator.
    """
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"dtype {dtype!r} is not one of {sorted(DTYPE_BYTES)}")
    params = float(entry.get("params_m") or 0.0) * 1e6
    return int(params * DTYPE_BYTES[dtype] * 1.25)


def available_memory_bytes() -> int | None:
    """Host memory available to this process, or ``None`` if unknown.

    ``psutil`` is preferred when installed.  The two fallbacks cover the
    platforms the campaign actually runs on: ``/proc/meminfo`` on Linux (the
    TPU image) and ``GlobalMemoryStatusEx`` on Windows (the owner's host).  A
    ``None`` means the guard reports that it did not check rather than guessing.
    """
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys)
        except Exception:
            return None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        return None
    return None


def memory_guard(entry: dict, dtype: str, device: str) -> dict:
    """Refuse a CPU load that cannot fit, before the download starts.

    A 32 GB float32 load on a 20 GB host does not fail cleanly: the OS starts
    swapping, the process either dies or takes hours, and the campaign artifact
    records a timeout instead of the real cause.  The guard turns that into one
    sentence.
    """
    need = estimate_memory_bytes(entry, dtype)
    if device != "cpu":
        return {"checked": False, "reason": f"device {device!r} is not CPU", "need_bytes": need}
    available = available_memory_bytes()
    if available is None:
        return {"checked": False, "reason": "available memory is unknown", "need_bytes": need}
    ok = need <= int(0.85 * available)
    if not ok:
        raise RuntimeError(
            f"{entry['id']}: loading {entry.get('params_m')}M parameters as {dtype} "
            f"needs about {need / 2**30:.1f} GiB, but only "
            f"{available / 2**30:.1f} GiB is available on this host. Use "
            "--dtype bfloat16, a smaller checkpoint, or a sharded device."
        )
    return {
        "checked": True,
        "need_bytes": need,
        "available_bytes": available,
        "headroom": available - need,
    }


def _tower(config: Any) -> Any:
    return getattr(config, "text_config", config)


def _rope_block(config: Any) -> dict:
    params = getattr(config, "rope_parameters", None)
    return dict(params) if isinstance(params, dict) else {}


def _float_field(config: Any, names: Sequence[str], default: float) -> float:
    block = _rope_block(config)
    for name in names:
        if name in block and not isinstance(block[name], dict):
            return float(block[name])
        value = getattr(config, name, None)
        if value is not None and not isinstance(value, dict):
            return float(value)
    return float(default)


def _int_field(config: Any, name: str) -> int | None:
    value = getattr(config, name, None)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def config_facts(model: Any) -> dict:
    """The architecture facts the registry claims, read from the live model.

    ``qk_norm`` is detected on the attention modules rather than inferred from
    ``model_type``: an implementation can drop the norm, and the registry must
    describe the code that will actually run.
    """
    cfg = getattr(model, "config", None)
    tower = _tower(cfg)
    attns = RM.attention_modules(model)
    head_dim = None
    n_kv = None
    if attns:
        head_dim = int(RM.head_dim_of(attns[0], tower))
        k_proj = getattr(attns[0], "k_proj", None)
        weight = getattr(k_proj, "weight", None)
        if weight is not None and head_dim:
            n_kv = int(weight.shape[0] // head_dim)
    if head_dim is None:
        head_dim = _int_field(tower, "head_dim")
    if head_dim is None:
        hidden = _int_field(tower, "hidden_size") or _int_field(tower, "n_embd")
        heads = _int_field(tower, "num_attention_heads") or _int_field(tower, "n_head")
        if hidden and heads:
            head_dim = hidden // heads
    if n_kv is None:
        n_kv = _int_field(tower, "num_key_value_heads") or _int_field(
            tower, "num_attention_heads"
        )
    qk_norm = any(
        hasattr(attn, "q_norm") or hasattr(attn, "k_norm") for attn in attns
    ) or bool(getattr(tower, "qk_norm", False))
    rope_block = _rope_block(tower)
    per_type = any(isinstance(value, dict) for value in rope_block.values())
    rope_theta = None if per_type else _float_field(
        tower, ("rope_theta", "rotary_emb_base"), 10_000.0
    )
    return {
        "model_type": str(getattr(cfg, "model_type", "") or ""),
        "hidden_size": _int_field(tower, "hidden_size") or _int_field(tower, "n_embd"),
        "num_hidden_layers": _int_field(tower, "num_hidden_layers")
        or _int_field(tower, "n_layer"),
        "num_attention_heads": _int_field(tower, "num_attention_heads")
        or _int_field(tower, "n_head"),
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "rope_theta": rope_theta,
        "rope_theta_by_type": (
            {
                name: float(block.get("rope_theta", 10_000.0))
                for name, block in rope_block.items()
                if isinstance(block, dict)
            }
            if per_type
            else None
        ),
        "rope_type_by_type": (
            {
                name: str(block.get("rope_type", "default"))
                for name, block in rope_block.items()
                if isinstance(block, dict)
            }
            if per_type
            else None
        ),
        "layer_types": list(getattr(tower, "layer_types", None) or []) or None,
        "partial_rotary_factor": _float_field(
            tower, ("partial_rotary_factor", "rotary_pct"), 1.0
        ),
        "qk_norm": qk_norm,
        "sliding_window": getattr(tower, "sliding_window", None),
        "attn_logit_softcapping": getattr(tower, "attn_logit_softcapping", None),
        "rope_local_base_freq": getattr(tower, "rope_local_base_freq", None),
        "sliding_window_pattern": getattr(tower, "sliding_window_pattern", None),
    }


def _same(expected: Any, actual: Any) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(expected) is bool(actual)
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-12)
    return expected == actual


def check_expected(model: Any, entry: dict) -> list[dict]:
    """Compare the registry's claims with the loaded config.

    Raises when a field disagrees.  A measurement on a checkpoint whose geometry
    is not the one that was pre-registered is not the pre-registered experiment,
    even if the code runs.
    """
    actual = config_facts(model)
    rows = []
    failures = []
    for name, expected in entry["expected"].items():
        got = actual.get(name)
        ok = _same(expected, got)
        rows.append({"field": name, "expected": expected, "actual": got, "ok": ok})
        if not ok:
            failures.append(f"{name}: expected {expected!r}, got {got!r}")
    if failures:
        raise RuntimeError(
            f"{entry['id']} does not match its registry entry: " + "; ".join(failures)
        )
    return rows


def provenance(entry: dict, texts: Sequence[str]) -> dict:
    """Everything needed to re-run and to disbelieve this artifact later."""
    return {
        "runner_schema": SCHEMA,
        "model_id": entry["id"],
        "revision_requested": entry["revision"],
        "registry_role": entry["role"],
        "registry_family": entry["family"],
        "registry_params_m": entry["params_m"],
        "registry_gated": entry["gated"],
        "registry_adapter": entry["adapter"],
        "registry_hardware": entry["hardware"],
        "git": git_state(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": RM._version("torch"),
        "transformers": RM._version("transformers"),
        "hostname": platform.node(),
        "text_sha256": [sha256_text(t) for t in texts],
        "n_texts": len(texts),
    }


def _headline(collapse: dict, useful: dict, softmax: dict | None) -> dict:
    window = next(
        (w for w in collapse.get("by_window", []) if int(w["span"]) == 4096), None
    )
    return {
        "channel_rel_mean_median_4096": (
            window["channel_rel_mean_median"] if window else None
        ),
        "channel_rel_minimax_median_4096": (
            window["channel_rel_minimax_median"] if window else None
        ),
        "score_rel_median_4096": window["score_rel_median"] if window else None,
        "past_threshold_fraction_4096": (
            window["past_threshold_fraction"] if window else None
        ),
        "sign_flip_fraction_pooled": useful.get("sign_flip_fraction_pooled"),
        "rel_err_median": useful.get("rel_err_median"),
        "softmax_log_odds_residual_max": (
            softmax.get("log_odds_residual_max") if softmax else None
        ),
        "softmax_centered_gradient_residual_max": (
            softmax.get("centered_gradient_residual_max") if softmax else None
        ),
        "softmax_participation_ratio_mean": (
            softmax.get("participation_ratio_mean") if softmax else None
        ),
    }


def run_model(
    entry: dict,
    *,
    seed: int,
    prompts: Sequence[str],
    windows: Sequence[int],
    n_pairs: int,
    distance_grid: Sequence[int],
    max_tokens: int,
    with_softmax: bool = True,
    softmax_max_tokens: int = 128,
    dtype: str = "float32",
    device: str = "cpu",
) -> dict:
    """Load once, validate the registry, run every requested measurement."""
    revision = None if entry["revision"] == "local" else entry["revision"]
    adapter = str(entry.get("adapter", "flat"))
    guard = (
        {"checked": False, "reason": "extracted manifest, no model load"}
        if adapter == "extracted"
        else memory_guard(entry, dtype, device)
    )
    if adapter == "own":
        from rope_attribution import own_model as OM

        checkpoint = entry.get("checkpoint")
        if not checkpoint:
            raise RuntimeError(
                f"{entry['id']}: adapter 'own' needs a 'checkpoint' path in the "
                "registry entry"
            )
        path = Path(checkpoint)
        if not path.exists():
            raise FileNotFoundError(
                f"{entry['id']}: trained checkpoint not found at {path}; the "
                "training run has not produced it yet"
            )
        loaded = OM.load_own_checkpoint(path, device=device)
    elif adapter == "gemma3":
        from rope_attribution import gemma3 as G3

        loaded = G3.load_gemma3(
            entry["id"],
            revision=revision,
            dtype=dtype,
            device=device,
            seed=seed,
        )
    elif adapter == "extracted":
        from rope_attribution import tpu_extract as TX

        manifest = entry.get("manifest")
        if not manifest:
            raise RuntimeError(
                f"{entry['id']}: adapter 'extracted' needs a 'manifest' path in "
                "the registry entry"
            )
        loaded = TX.extracted_loaded(manifest)
    else:
        loaded = RM.load_model(
            entry["id"],
            seed=seed,
            revision=revision,
            dtype=dtype,
            device=device,
        )
    if revision is not None and loaded.revision not in (None, revision):
        raise RuntimeError(
            f"{entry['id']}: registry pins {revision}, loaded {loaded.revision}"
        )
    checks = check_expected(loaded.model, entry)
    prov = provenance(entry, prompts)
    prov["revision_resolved"] = loaded.revision
    prov["dtype"] = dtype
    prov["device"] = device
    prov["memory_guard"] = guard
    if adapter == "own":
        prov["checkpoint"] = str(entry["checkpoint"])
        prov["checkpoint_sha256"] = sha256_file(entry["checkpoint"])
    try:
        collapse = PC.measure_model(
            entry["id"],
            seed=seed,
            prompts=prompts,
            windows=windows,
            n_pairs=n_pairs,
            loaded=loaded,
        )
        useful = U.measure_model(
            entry["id"],
            seed=seed,
            prompts=prompts,
            deltas=np.asarray(distance_grid, dtype=np.int64),
            n_pairs=n_pairs,
            loaded=loaded,
        )
        softmax = (
            SD.measure_model(
                entry["id"],
                seed=seed,
                prompts=prompts[:1],
                max_tokens=min(int(max_tokens), int(softmax_max_tokens)),
                loaded=loaded,
            )
            if with_softmax and adapter != "own"
            else None
        )
    finally:
        del loaded
    return {
        "schema": SCHEMA,
        "status": "ok",
        "provenance": prov,
        "registry_checks": checks,
        "collapse": collapse,
        "usefulness": useful,
        "softmax_decomposition": softmax,
        "softmax_note": (
            "skipped: the local trainer does not expose post-softmax attention "
            "probabilities; the exactness check runs on the public checkpoints"
            if with_softmax and adapter == "own"
            else None
        ),
        "headline": _headline(collapse, useful, softmax),
    }


def _jsonable(value: Any) -> Any:
    """Recursively convert NumPy scalars/arrays and reject NaN."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"artifact contains a non-finite float: {value!r}")
    return value


def write_results(payload: dict, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return out


def run_campaign(
    registry: dict,
    *,
    model_ids: Sequence[str] | None = None,
    seed: int | None = None,
    prompts: Sequence[str] | None = None,
    windows: Sequence[int] | None = None,
    n_pairs: int | None = None,
    max_tokens: int | None = None,
    with_softmax: bool = True,
    softmax_max_tokens: int = 128,
    dtype: str = "float32",
    device: str = "cpu",
    existing: dict | None = None,
) -> dict:
    """Run every requested entry, recording failures instead of aborting."""
    campaign = dict(registry.get("campaign", {}))
    seed = int(campaign.get("seed", RM.DEFAULT_SEED) if seed is None else seed)
    prompts = tuple(RM.DEFAULT_PROMPTS if prompts is None else prompts)
    windows = tuple(campaign.get("windows", PC.WINDOWS) if windows is None else windows)
    distance_grid = tuple(campaign.get("distance_grid", U.DISTANCE_GRID))
    n_pairs = int(PC.N_CONTENT_PAIRS if n_pairs is None else n_pairs)
    max_tokens = int(campaign.get("max_tokens", 512) if max_tokens is None else max_tokens)

    block = {
        "seed": seed,
        "windows": [int(w) for w in windows],
        "distance_grid": [int(d) for d in distance_grid],
        "n_pairs": n_pairs,
        "max_tokens": max_tokens,
        "softmax_max_tokens": softmax_max_tokens,
        "with_softmax": with_softmax,
    }
    if existing is not None:
        # ``--resume`` retries rows of *this* campaign.  A different seed, grid
        # or token budget is a new campaign, and splicing its rows into an old
        # artifact would leave one top-level block describing two experiments.
        previous = existing.get("campaign")
        if not isinstance(previous, dict):
            raise ValueError(
                "resume refused: the existing artifact has no campaign block, so "
                "its rows were not measured under this pre-registration"
            )
        for key, value in block.items():
            if previous.get(key) != value:
                raise ValueError(
                    f"resume refused: the existing artifact was measured with "
                    f"{key}={previous.get(key)!r}, this run uses {value!r}; a "
                    "changed campaign block is a new campaign, not a resume"
                )

    wanted = set(model_ids) if model_ids is not None else None
    if wanted is None:
        # Default means "the pre-registered baseline set", not "everything that
        # might one day run".  ``planned`` entries are promoted to ``baseline``
        # after their first successful campaign; until then they need an
        # explicit ``model_ids`` request, so a default invocation cannot pull a
        # gated 8B checkpoint or an adapter that does not exist yet.
        entries = [
            entry for entry in registry["models"] if entry["status"] == "baseline"
        ]
    else:
        entries = [entry for entry in registry["models"] if entry["id"] in wanted]
        missing = wanted - {entry["id"] for entry in entries}
        if missing:
            raise ValueError(f"registry has no entry for {sorted(missing)}")

    rows = list((existing or {}).get("models", []))
    done = {
        row.get("provenance", {}).get("model_id")
        for row in rows
        if row.get("status") == "ok"
    }
    entries = [entry for entry in entries if entry["id"] not in done]
    retry = {entry["id"] for entry in entries}
    rows = [
        row
        for row in rows
        if row.get("provenance", {}).get("model_id") not in retry
    ]
    for entry in entries:
        try:
            rows.append(
                run_model(
                    entry,
                    seed=seed,
                    prompts=prompts,
                    windows=windows,
                    n_pairs=n_pairs,
                    distance_grid=distance_grid,
                    max_tokens=max_tokens,
                    with_softmax=with_softmax,
                    softmax_max_tokens=softmax_max_tokens,
                    dtype=dtype,
                    device=device,
                )
            )
        except Exception as exc:
            rows.append(
                {
                    "schema": SCHEMA,
                    "status": "error",
                    "provenance": provenance(entry, prompts),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

    return {
        "schema": SCHEMA,
        "campaign": {**block, "dtype": dtype, "device": device},
        "models": rows,
        "n_models": len(rows),
        "n_errors": sum(1 for row in rows if row["status"] == "error"),
    }


def plan_campaign(
    registry: dict,
    *,
    model_ids: Sequence[str] | None = None,
    dtype: str = "float32",
    device: str = "cpu",
) -> list[dict]:
    """What a campaign would run, without loading a checkpoint.

    The plan is the answer to "did I ask for the right models" before a
    multi-hour download.  It records the registry status, the adapter, the
    expected geometry, whether a local checkpoint exists, and the memory
    estimate, so a missing file or an impossible dtype shows up as a line in a
    table rather than as a traceback after the download.
    """
    wanted = set(model_ids) if model_ids is not None else None
    if wanted is None:
        entries = [
            entry for entry in registry["models"] if entry["status"] == "baseline"
        ]
    else:
        entries = [entry for entry in registry["models"] if entry["id"] in wanted]
        missing = wanted - {entry["id"] for entry in entries}
        if missing:
            raise ValueError(f"registry has no entry for {sorted(missing)}")
    plan = []
    for entry in entries:
        checkpoint = entry.get("checkpoint")
        exists = None
        if checkpoint:
            exists = Path(checkpoint).exists()
        plan.append(
            {
                "id": entry["id"],
                "status": entry["status"],
                "adapter": entry["adapter"],
                "hardware": entry["hardware"],
                "gated": entry["gated"],
                "revision": entry["revision"],
                "checkpoint": checkpoint,
                "checkpoint_exists": exists,
                "estimated_bytes": estimate_memory_bytes(entry, dtype),
                "expected": entry["expected"],
            }
        )
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("configs/models.json"))
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=Path("results/law_campaign.json"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--softmax-max-tokens", type=int, default=128)
    parser.add_argument("--skip-softmax", action="store_true")
    parser.add_argument("--n-pairs", type=int, default=None)
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=sorted(DTYPE_BYTES),
        help="weight dtype; bfloat16 for checkpoints that do not fit in float32",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device for the loaded checkpoint (cpu, cuda, xla)",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="print what would run and exit without loading a checkpoint",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep successful rows in --out and run only the missing models",
    )
    args = parser.parse_args(argv)

    registry = load_registry(args.registry)
    if args.plan:
        plan = plan_campaign(
            registry,
            model_ids=args.models,
            dtype=args.dtype,
            device=args.device,
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    existing = None
    if args.resume and args.out.exists():
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        if existing.get("schema") != SCHEMA:
            raise ValueError(
                f"{args.out}: schema is {existing.get('schema')!r}, expected {SCHEMA!r}"
            )
    payload = run_campaign(
        registry,
        model_ids=args.models,
        seed=args.seed,
        max_tokens=args.max_tokens,
        with_softmax=not args.skip_softmax,
        softmax_max_tokens=args.softmax_max_tokens,
        n_pairs=args.n_pairs,
        dtype=args.dtype,
        device=args.device,
        existing=existing,
    )
    write_results(payload, args.out)
    print(
        f"wrote {args.out} ({payload['n_models']} models, "
        f"{payload['n_errors']} errors)"
    )
    return 1 if payload["n_errors"] else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
