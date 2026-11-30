"""Load the text tower of a Gemma 3 checkpoint into the measurement API.

Gemma 3 is the first checkpoint in the campaign with two rotary geometries in
one network.  Sliding-attention layers rotate at ``rope_local_base_freq``
(10k), full-attention layers at ``rope_theta`` (1M) with a linear position
scale of 8, and every layer normalises q and k after the projection and before
RoPE.  None of that breaks the window law: each layer is still a plain rotation,
so the law holds layer by layer with that layer's ladder.  What it does break is
the flat reader in ``real_model.load_model``, which takes one theta for the whole
network.

The 4B checkpoint is multimodal (``Gemma3ForConditionalGeneration``).  Its text
tower is ``model.language_model`` and its config is a ``Gemma3TextConfig``; the
vision tower is irrelevant to QK attribution and is kept only because the
weights are stored in one file.  This module returns the text tower itself, so
``real_model.collect_head_vectors`` hooks the same ``q_proj``/``k_proj`` modules
it hooks for Llama and Qwen.

Why a separate loader instead of a branch in ``load_model``
-----------------------------------------------------------
``load_model`` is the path every existing measurement and test uses.  Teaching
it to return a submodule would make ``loaded.model`` mean two different things
depending on the checkpoint.  A separate function keeps the HF path exact and
makes the Gemma 3 path explicit at the one call site that needs it: the
campaign runner.
"""

from __future__ import annotations

from typing import Any

from rope_attribution import real_model as RM

__all__ = ["load_gemma3", "text_tower", "gemma3_requirements"]

#: The adapters this module can measure.  ``gemma3_text`` is the text-only
#: checkpoint family; ``gemma3`` is the multimodal family whose text tower is
#: extracted.
GEMMA3_TYPES = ("gemma3", "gemma3_text")


def gemma3_requirements() -> dict:
    """What the adapter needs, for the registry and the docs."""
    return {
        "transformers": ">=4.50",
        "attn_implementation": "eager",
        "text_tower": "model.language_model for multimodal, model for text-only",
        "rope": "per-layer ladders read from the checkpoint's rotary module",
    }


def text_tower(model: Any) -> Any:
    """The module that owns the language-model blocks.

    ``Gemma3ForConditionalGeneration`` nests the tower at
    ``model.model.language_model``; ``Gemma3ForCausalLM`` is the tower plus a
    head, so the model itself is the right object.  The function refuses a
    structure it does not recognise rather than guessing.
    """
    inner = getattr(model, "model", None)
    language = getattr(inner, "language_model", None)
    if language is not None:
        return language
    if hasattr(model, "layers") and hasattr(model, "rotary_emb"):
        return model
    if hasattr(inner, "layers") and hasattr(inner, "rotary_emb"):
        return inner
    raise TypeError(
        f"{type(model).__name__} does not expose a Gemma 3 text tower: expected "
        "model.language_model or a text model with .layers and .rotary_emb"
    )


def _resolve_dtype(torch: Any, dtype: str) -> Any:
    value = getattr(torch, str(dtype), None)
    if not isinstance(value, torch.dtype):
        raise ValueError(
            f"dtype {dtype!r} is not a torch dtype; use 'float32', 'bfloat16' "
            "or 'float16'"
        )
    return value


def load_gemma3(
    model_id: str,
    *,
    revision: str | None = None,
    dtype: str = "float32",
    device: str = "cpu",
    seed: int = RM.DEFAULT_SEED,
    tokenizer: Any | None = None,
) -> RM.Loaded:
    """Load a Gemma 3 checkpoint and return its text tower as ``Loaded``.

    The returned object behaves like every other ``Loaded``: ``model`` is the
    module whose attention blocks are hooked, ``config`` is the text config, and
    ``revision`` is the Hub commit actually resolved.  The caller must keep the
    returned object alive; the text tower is a submodule of the multimodal
    parent, and Python keeps the parent alive through the reference only while
    the tower is reachable from it.
    """
    torch = RM._require_torch()
    if not RM.TRANSFORMERS_AVAILABLE:
        raise RuntimeError(
            "transformers is not installed; see real_model_requirements.txt"
        )
    torch.set_num_threads(RM.NUM_THREADS)
    torch.manual_seed(seed)
    torch_dtype = _resolve_dtype(torch, dtype)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    pin = {"revision": revision} if revision is not None else {}
    cfg = AutoConfig.from_pretrained(model_id, **pin)
    model_type = str(getattr(cfg, "model_type", ""))
    if model_type not in GEMMA3_TYPES:
        raise ValueError(
            f"{model_id} is {model_type!r}, not a Gemma 3 checkpoint "
            f"({', '.join(GEMMA3_TYPES)})"
        )

    tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_id, **pin)
    if model_type == "gemma3":
        from transformers import AutoModelForImageTextToText

        parent = AutoModelForImageTextToText.from_pretrained(
            model_id, attn_implementation="eager", dtype=torch_dtype, **pin
        )
        parent.to(device)
        parent.eval()
        for parameter in parent.parameters():
            parameter.requires_grad_(False)
        model = text_tower(parent)
        resolved = getattr(parent.config, "_commit_hash", None)
        owner = parent
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, attn_implementation="eager", dtype=torch_dtype, **pin
        )
        model.to(device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        resolved = getattr(model.config, "_commit_hash", None)
        owner = model

    reason = RM.unsupported_architecture(model.config)
    if reason:
        raise NotImplementedError(f"{model_id}: {reason}")
    if revision is not None and resolved is not None and resolved != revision:
        raise RuntimeError(
            f"{model_id}: asked for revision {revision}, loaded {resolved}"
        )
    loaded = RM.Loaded(
        model_id=model_id,
        model=model,
        tokenizer=tokenizer,
        revision=resolved or revision,
    )
    # Keep the multimodal parent reachable for the lifetime of the tower.  A
    # submodule does not reference its parent, and the parent owns the storage
    # the tower's parameters point into.
    loaded.owner = owner
    return loaded
