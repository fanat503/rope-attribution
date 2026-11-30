"""Gemma 3: two rotary ladders, QK-norm, and the text tower of a multimodal file.

Gemma 3 is the checkpoint that would quietly break a flat adapter: sliding
layers rotate at 10k, full-attention layers at 1M with a linear factor of 8, and
both normalise q and k before RoPE.  A flat reader would take one theta, one
ladder, and a pre-norm tensor, and still return finite numbers.

Mutation verdicts
-----------------
* ``test_validate_config_reads_both_ladders`` fails if the adapter collapses the
  per-type ``rope_parameters`` into one theta.
* ``test_collect_uses_each_layers_ladder`` fails if every layer is rotated with
  layer 0's frequency, because the full-attention rows then differ by the 8x
  linear scale.
* ``test_qk_norm_is_applied_before_capture`` fails if the capture hooks the raw
  projection instead of the normalised tensor.
* ``test_the_gemma4_shape_is_still_refused`` fails if the guard is loosened to
  "any per-type rope is fine", which would also admit ``proportional`` RoPE and
  a different head width for full attention.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rope_attribution import gemma3 as G3
from rope_attribution import law_campaign as LC
from rope_attribution import position_free_collapse as PC
from rope_attribution import real_model as RM
from rope_attribution.rope import inv_freq

TEXT = {
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "vocab_size": 128,
    "sliding_window": 8,
    "sliding_window_pattern": 2,
    "rope_theta": 1_000_000.0,
    "rope_local_base_freq": 10_000.0,
    "rope_scaling": {"rope_type": "linear", "factor": 8.0},
}

VISION = {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "image_size": 16,
    "patch_size": 8,
}


class StubTokenizer:
    def __call__(self, text, return_tensors="pt"):
        return {"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])}


def _text_model():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Gemma3TextConfig(**TEXT)
    return transformers.Gemma3ForCausalLM(cfg).eval()


def _multimodal():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Gemma3Config(text_config=dict(TEXT), vision_config=dict(VISION))
    return transformers.Gemma3ForConditionalGeneration(cfg).eval()


def test_validate_config_reads_both_ladders() -> None:
    model = _text_model()
    report = RM.validate_config(model)
    assert report["per_layer_ladders"] is True
    assert report["rope_theta_declared"] is None
    assert report["rope_theta_by_type"] == {
        "sliding_attention": 10_000.0,
        "full_attention": 1_000_000.0,
    }
    assert report["rope_type_by_type"] == {
        "sliding_attention": "default",
        "full_attention": "linear",
    }
    assert report["rope_dim"] == TEXT["head_dim"]
    assert report["config_matches_checkpoint"] is True


def test_collect_uses_each_layers_ladder() -> None:
    """Layer 0 is sliding, layer 1 is full attention with the 8x scale.

    Mutation verdict: using one ladder for both layers makes the second row
    differ from ``inv_freq(16, 1e6) / 8`` by the factor itself.
    """
    model = _text_model()
    hv = RM.collect_head_vectors(model, StubTokenizer(), "x")
    assert hv.freqs is not None
    assert hv.freqs.shape == (2, TEXT["head_dim"] // 2)
    assert np.allclose(hv.freqs[0], inv_freq(TEXT["head_dim"], 10_000.0))
    assert np.allclose(hv.freqs[1], inv_freq(TEXT["head_dim"], 1_000_000.0) / 8.0)
    assert hv.qk_norm is True
    assert hv.q_hat.shape == (2, TEXT["num_attention_heads"], 8, TEXT["head_dim"])


def test_qk_norm_is_applied_before_capture() -> None:
    model = _text_model()
    attn = RM.attention_modules(model)[0]
    hv = RM.collect_head_vectors(model, StubTokenizer(), "x")
    # Re-derive layer 0's q from the module's own projection and norm.
    with torch.no_grad():
        x = model.model.embed_tokens(torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]))
        for layer in model.model.layers[:1]:
            x = layer.input_layernorm(x)
            q, _k = RM._qkv_projector(attn)(x)
            q = q.view(1, 8, TEXT["num_attention_heads"], TEXT["head_dim"])
            q = q.transpose(1, 2)[0].numpy().astype(np.float64)
    assert np.allclose(hv.q_hat[0], q, atol=1e-6)


def test_config_facts_report_the_per_type_geometry() -> None:
    model = _text_model()
    facts = LC.config_facts(model)
    assert facts["model_type"] == "gemma3_text"
    assert facts["rope_theta"] is None
    assert facts["rope_theta_by_type"] == {
        "sliding_attention": 10_000.0,
        "full_attention": 1_000_000.0,
    }
    assert facts["qk_norm"] is True
    assert facts["layer_types"] == ["sliding_attention", "full_attention"]


def test_the_measurements_run_on_per_layer_ladders() -> None:
    model = _text_model()
    loaded = RM.Loaded("tiny/gemma3", model, StubTokenizer())
    row = PC.measure_model(
        "tiny/gemma3",
        prompts=("x",),
        windows=(2, 4),
        n_pairs=2,
        loaded=loaded,
    )
    assert row["freqs_by_layer"] is not None
    assert len(row["freqs_by_layer"]) == 2
    assert row["n_heads"] == TEXT["num_attention_heads"]


def test_the_gemma4_shape_is_still_refused() -> None:
    """Different head widths and ``proportional`` RoPE are not Gemma 3.

    Mutation verdict: admitting every per-type rope block lets this config
    through, and the adapter would then measure a 256-wide tensor the model
    rotates only partly.
    """
    gemma4 = {
        "model_type": "gemma4_text",
        "head_dim": 256,
        "global_head_dim": 512,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1_000_000.0},
        },
    }
    reason = RM.unsupported_architecture(gemma4)
    assert reason is not None
    assert "global_head_dim" in reason or "not a pure rotation" in reason


def test_a_nested_text_config_is_still_refused_by_the_flat_loader() -> None:
    nested = {
        "model_type": "gemma3",
        "text_config": {
            "model_type": "gemma3_text",
            "head_dim": 16,
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
                "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0},
            },
            "layer_types": ["sliding_attention", "full_attention"],
        },
    }
    reason = RM.unsupported_architecture(nested)
    assert reason is not None
    assert "text_config" in reason


def test_text_tower_extracts_the_language_model() -> None:
    model = _multimodal()
    tower = G3.text_tower(model)
    assert tower is model.model.language_model
    assert tower.config.model_type == "gemma3_text"


def test_load_gemma3_loads_a_text_checkpoint(tmp_path) -> None:
    model = _text_model()
    model.save_pretrained(tmp_path)
    loaded = G3.load_gemma3(str(tmp_path), tokenizer=StubTokenizer())
    assert loaded.model.config.model_type == "gemma3_text"
    assert loaded.revision is None
    hv = RM.collect(loaded, "x")
    assert hv.freqs is not None
    assert RM.validate_config(loaded.model)["config_matches_checkpoint"] is True


def test_load_gemma3_extracts_the_text_tower_of_a_multimodal_checkpoint(tmp_path) -> None:
    model = _multimodal()
    model.save_pretrained(tmp_path)
    loaded = G3.load_gemma3(str(tmp_path), tokenizer=StubTokenizer())
    assert loaded.model.config.model_type == "gemma3_text"
    assert loaded.owner is not None
    hv = RM.collect(loaded, "x")
    assert hv.q_hat.shape[0] == 2


def test_load_gemma3_refuses_a_non_gemma_checkpoint(tmp_path) -> None:
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
    )
    transformers.LlamaForCausalLM(cfg).save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="not a Gemma 3"):
        G3.load_gemma3(str(tmp_path), tokenizer=StubTokenizer())
