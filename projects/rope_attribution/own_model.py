"""Load a checkpoint written by ``train.py`` into the campaign's measurement API.

The trained model is not a Hugging Face model.  Its blocks take the cos/sin
buffers as arguments and store the pre-RoPE projections in a capture dict.
Teaching ``real_model.collect_head_vectors`` a second forward convention would
put a second architecture assumption in the adapter that the rest of the
repository has to keep in sync.  Instead this module wraps the checkpoint in the
two things the measurements need:

* a config object with the fields ``real_model.validate_config`` reads, and a
  ``rotary_emb`` shim exposing the ladder the trainer built;
* a ``collect`` callable returning ``HeadVectors`` from the model's own
  ``capture["pre_rope"]`` dict, so the same measurement functions run unchanged.

The checkpoint format is ``rope_attribution/train-checkpoint/v1``: a
``state_dict`` plus the config needed to rebuild the module.  The tokenizer is
not stored; the trainer pins GPT-2, so the loader defaults to it and records the
choice.  A caller that needs a different tokenizer can pass one, and a test can
pass a stub.

Why this is not a second adapter
--------------------------------
The per-pair algebra only needs the unrotated ``q``/``k`` projections and the
frequency ladder.  Both are exactly what the trainer already exposes.  The
loader therefore reuses ``train.build_model`` rather than reimplementing the
blocks, and the only new code is the config shim and the capture reshape.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from rope_attribution import real_model as RM
from rope_attribution.rope import inv_freq
from rope_attribution.train import ROPE_BASE, build_model

__all__ = [
    "SCHEMA",
    "OwnConfig",
    "read_checkpoint",
    "config_from_checkpoint",
    "load_own_checkpoint",
    "collect_own_head_vectors",
    "own_config_facts",
]

SCHEMA = "rope_attribution/own-model/v1"

REQUIRED_CONFIG_KEYS = ("dim", "n_heads", "head_dim", "n_layers", "ffn", "vocab", "ctx")


def _require_torch():
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on the optional stack
        raise RuntimeError(
            "torch is not installed; see real_model_requirements.txt"
        ) from exc
    return torch


class OwnConfig(SimpleNamespace):
    """The subset of a Hugging Face config that ``real_model`` reads.

    ``rope_parameters`` is the unified block the current ``transformers``
    exposes; keeping the same shape means ``validate_config`` needs no branch
    for the local model.  A plain ``SimpleNamespace`` subclass rather than a
    dataclass: the fields are exactly the keyword arguments the caller passes,
    and a dataclass with no declared fields would reject them.
    """


def read_checkpoint(path: str | Path) -> dict:
    """Read a training checkpoint, refusing a foreign format.

    The payload includes the config alongside the tensors, so the loader uses
    ``weights_only=False``. That is safe only because the file is produced by
    this repository's own trainer and is read from the local filesystem; do not
    point this function at an untrusted download. The format tag is checked
    before any tensor is touched.
    """
    torch = _require_torch()
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} does not contain a checkpoint object")
    if payload.get("format") != "rope_attribution/train-checkpoint/v1":
        raise ValueError(
            f"{path}: format is {payload.get('format')!r}, expected "
            "'rope_attribution/train-checkpoint/v1'"
        )
    missing = [key for key in ("config", "model", "step", "n_params") if key not in payload]
    if missing:
        raise ValueError(f"{path}: checkpoint is missing {missing}")
    return payload


def config_from_checkpoint(payload: dict) -> OwnConfig:
    """Build the config shim from a checkpoint's stored training config."""
    raw = payload.get("config")
    if not isinstance(raw, dict):
        raise ValueError("checkpoint config must be an object")
    missing = [key for key in REQUIRED_CONFIG_KEYS if key not in raw]
    if missing:
        raise ValueError(f"training config is missing {missing}")
    dim = int(raw["dim"])
    n_heads = int(raw["n_heads"])
    head_dim = int(raw["head_dim"])
    if n_heads * head_dim != dim:
        raise ValueError(
            f"n_heads*head_dim = {n_heads * head_dim} must equal dim = {dim}"
        )
    return OwnConfig(
        model_type="own",
        hidden_size=dim,
        n_embd=dim,
        num_hidden_layers=int(raw["n_layers"]),
        num_attention_heads=n_heads,
        num_key_value_heads=n_heads,
        head_dim=head_dim,
        max_position_embeddings=int(raw["ctx"]),
        vocab_size=int(raw["vocab"]),
        rope_parameters={
            "rope_theta": float(ROPE_BASE),
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
        },
        qk_norm=False,
        checkpoint_format=SCHEMA,
    )


def _rotary_shim(head_dim: int, base: float = ROPE_BASE):
    """A module with an ``inv_freq`` buffer, so ``find_rotary`` sees the ladder."""
    torch = _require_torch()
    import torch.nn as nn

    class RotaryEmbedding(nn.Module):
        """Named to match ``real_model.find_rotary``'s suffix test."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer(
                "inv_freq",
                torch.from_numpy(inv_freq(head_dim, base)).to(torch.float32),
            )

    return RotaryEmbedding()


def _default_tokenizer(vocab_size: int) -> Any:
    """GPT-2, the tokenizer the trainer pins, with a size check."""
    try:
        from transformers import GPT2TokenizerFast
    except Exception as exc:  # pragma: no cover - depends on the optional stack
        raise RuntimeError(
            "transformers is not installed; pass an explicit tokenizer"
        ) from exc
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    if int(tokenizer.vocab_size) != int(vocab_size):
        raise ValueError(
            f"GPT-2 has vocab {tokenizer.vocab_size}, checkpoint expects {vocab_size}"
        )
    return tokenizer


def collect_own_head_vectors(
    model: Any,
    tokenizer: Any,
    text: str,
    max_tokens: int | None = None,
) -> RM.HeadVectors:
    """One forward pass; read the trainer's own pre-RoPE capture."""
    torch = _require_torch()
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    if max_tokens is not None and ids.shape[1] > max_tokens:
        ids = ids[:, :max_tokens]
    if ids.shape[0] != 1:
        raise ValueError("expected a single sequence, got batch size != 1")
    ctx = int(getattr(model.config, "max_position_embeddings", 0))
    if ctx and ids.shape[1] > ctx:
        raise ValueError(
            f"sequence of {ids.shape[1]} tokens exceeds the model context {ctx}"
        )

    capture: dict[str, dict[int, tuple[Any, Any]]] = {}
    with torch.no_grad():
        model(ids, capture=capture)
    pre = capture.get("pre_rope", {})
    n_layers = int(model.config.num_hidden_layers)
    if sorted(pre) != list(range(n_layers)):
        raise RuntimeError(
            f"capture has layers {sorted(pre)}, expected 0..{n_layers - 1}"
        )

    qs, ks = [], []
    for index in range(n_layers):
        q, k = pre[index]
        if q.shape[0] != 1 or k.shape[0] != 1:
            raise ValueError("capture must hold a single sequence")
        qs.append(q[0].permute(1, 0, 2).detach().cpu().numpy())
        ks.append(k[0].permute(1, 0, 2).detach().cpu().numpy())
    q_hat = np.stack(qs, axis=0).astype(np.float64)
    k_hat = np.stack(ks, axis=0).astype(np.float64)
    return RM.HeadVectors(
        q_hat=q_hat,
        k_hat=k_hat,
        head_dim=int(q_hat.shape[-1]),
        n_layers=n_layers,
        n_heads=int(q_hat.shape[1]),
        n_kv_heads=int(q_hat.shape[1]),
        n_kv_groups=1,
        qk_norm=False,
    )


def load_own_checkpoint(
    path: str | Path,
    *,
    device: str = "cpu",
    tokenizer: Any | None = None,
) -> RM.Loaded:
    """Rebuild the trained model and return a ``Loaded`` the campaign can use."""
    payload = read_checkpoint(path)
    config = config_from_checkpoint(payload)
    model = build_model(dict(payload["config"]), device=device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.config = config
    model.rotary_emb = _rotary_shim(int(config.head_dim), float(ROPE_BASE))
    if tokenizer is None:
        tokenizer = _default_tokenizer(int(config.vocab_size))

    def collect(text: str, max_tokens: int | None = None) -> RM.HeadVectors:
        return collect_own_head_vectors(model, tokenizer, text, max_tokens=max_tokens)

    return RM.Loaded(
        model_id=f"local:{Path(path).stem}",
        model=model,
        tokenizer=tokenizer,
        revision=None,
        collect=collect,
    )


def own_config_facts(config: OwnConfig) -> dict:
    """The registry fields a local checkpoint can answer, in the runner's shape."""
    return {
        "model_type": config.model_type,
        "hidden_size": int(config.hidden_size),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": int(config.head_dim),
        "rope_theta": float(config.rope_parameters["rope_theta"]),
        "partial_rotary_factor": float(
            config.rope_parameters["partial_rotary_factor"]
        ),
        "qk_norm": bool(config.qk_norm),
        "sliding_window": None,
    }
