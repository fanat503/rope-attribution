"""The own-checkpoint loader: rebuild, capture, validate, campaign.

The trained model is not a Hugging Face checkpoint, so it is the one adapter
that can silently measure the wrong tensor if the capture reshape or the
frequency shim is off.  These tests build a deliberately tiny checkpoint with
the real ``train.build_model`` and compare the loader's output against a direct
forward pass.

Mutation verdicts
-----------------
* ``test_collect_matches_a_direct_forward`` fails if the capture is read before
  the projection, at the wrong axis, or with the head axis flattened.
* ``test_validate_config_finds_the_trainer_ladder`` fails if the rotary shim is
  not named so ``find_rotary`` sees it, or if the ladder length is wrong.
* ``test_run_model_campaign_row_is_clean`` fails if the runner does not dispatch
  the ``own`` adapter, or if it tries the softmax check the trainer cannot
  supply.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from rope_attribution import law_campaign as LC
from rope_attribution import own_model as OM
from rope_attribution import real_model as RM
from rope_attribution.train import build_model

CONFIG = {
    "dim": 32,
    "n_heads": 2,
    "head_dim": 16,
    "n_layers": 2,
    "ffn": 64,
    "vocab": 64,
    "ctx": 32,
}


class StubTokenizer:
    vocab_size = 64

    def __call__(self, text, return_tensors="pt"):
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        return {"input_ids": ids}


def _checkpoint(tmp_path):
    torch.manual_seed(0)
    model = build_model(dict(CONFIG))
    path = tmp_path / "tiny.pt"
    torch.save(
        {
            "format": "rope_attribution/train-checkpoint/v1",
            "config": dict(CONFIG),
            "model": model.state_dict(),
            "step": 3,
            "n_params": sum(p.numel() for p in model.parameters()),
        },
        path,
    )
    return path


def test_load_rebuilds_the_checkpoint_exactly(tmp_path) -> None:
    path = _checkpoint(tmp_path)
    loaded = OM.load_own_checkpoint(path, tokenizer=StubTokenizer())
    assert loaded.model_id == "local:tiny"
    assert loaded.revision is None
    assert loaded.config.num_hidden_layers == CONFIG["n_layers"]
    assert loaded.model.training is False
    assert not any(p.requires_grad for p in loaded.model.parameters())


def test_collect_matches_a_direct_forward(tmp_path) -> None:
    """The loader's capture is the same tensor a forward pass produces.

    Mutation verdict: swapping the ``permute(1, 0, 2)`` for a reshape would mix
    tokens with heads; the direct comparison then fails on every non-square
    token/head pair.
    """
    path = _checkpoint(tmp_path)
    loaded = OM.load_own_checkpoint(path, tokenizer=StubTokenizer())
    hv = RM.collect(loaded, "ignored")
    assert hv.q_hat.shape == (CONFIG["n_layers"], CONFIG["n_heads"], 5, CONFIG["head_dim"])
    assert hv.k_hat.shape == hv.q_hat.shape
    assert hv.freqs is None
    assert hv.n_kv_heads == CONFIG["n_heads"]

    capture = {}
    with torch.no_grad():
        loaded.model(torch.tensor([[1, 2, 3, 4, 5]]), capture=capture)
    expected = capture["pre_rope"][0][0][0].permute(1, 0, 2).numpy().astype(np.float64)
    assert np.array_equal(hv.q_hat[0], expected)


def test_validate_config_finds_the_trainer_ladder(tmp_path) -> None:
    path = _checkpoint(tmp_path)
    loaded = OM.load_own_checkpoint(path, tokenizer=StubTokenizer())
    report = RM.validate_config(loaded.model)
    assert report["checkpoint_inv_freq_found"] is True
    assert report["model_type"] == "own"
    assert report["rope_dim"] == CONFIG["head_dim"]
    assert report["lengths_agree"] is True
    assert report["config_matches_checkpoint"] is True


def test_config_facts_match_the_registry_shape(tmp_path) -> None:
    path = _checkpoint(tmp_path)
    loaded = OM.load_own_checkpoint(path, tokenizer=StubTokenizer())
    facts = LC.config_facts(loaded.model)
    assert facts["model_type"] == "own"
    assert facts["hidden_size"] == CONFIG["dim"]
    assert facts["num_hidden_layers"] == CONFIG["n_layers"]
    assert facts["num_attention_heads"] == CONFIG["n_heads"]
    assert facts["num_key_value_heads"] == CONFIG["n_heads"]
    assert facts["head_dim"] == CONFIG["head_dim"]
    assert facts["rope_theta"] == 10000.0
    assert facts["qk_norm"] is False


def test_read_checkpoint_refuses_a_foreign_format(tmp_path) -> None:
    path = tmp_path / "foreign.pt"
    torch.save({"format": "something/else", "config": {}, "model": {}, "step": 0, "n_params": 0}, path)
    with pytest.raises(ValueError, match="format"):
        OM.read_checkpoint(path)


def test_read_checkpoint_names_missing_keys(tmp_path) -> None:
    path = tmp_path / "partial.pt"
    torch.save({"format": "rope_attribution/train-checkpoint/v1", "config": {}}, path)
    with pytest.raises(ValueError, match="missing"):
        OM.read_checkpoint(path)


def test_config_from_checkpoint_refuses_a_bad_head_product() -> None:
    with pytest.raises(ValueError, match="must equal"):
        OM.config_from_checkpoint(
            {"config": {**CONFIG, "n_heads": 3}}
        )


def _entry(path) -> dict:
    return {
        "id": "local:tiny",
        "revision": "local",
        "role": "own-model",
        "family": "own",
        "params_m": 0.01,
        "gated": False,
        "adapter": "own",
        "hardware": "cpu",
        "status": "blocked-checkpoint",
        "checkpoint": str(path),
        "expected": {
            "model_type": "own",
            "hidden_size": CONFIG["dim"],
            "num_hidden_layers": CONFIG["n_layers"],
            "num_attention_heads": CONFIG["n_heads"],
            "num_key_value_heads": CONFIG["n_heads"],
            "head_dim": CONFIG["head_dim"],
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "qk_norm": False,
        },
    }


def test_run_model_campaign_row_is_clean(tmp_path, monkeypatch) -> None:
    path = _checkpoint(tmp_path)
    monkeypatch.setattr(
        OM, "_default_tokenizer", lambda _vocab: StubTokenizer()
    )
    row = LC.run_model(
        _entry(path),
        seed=7,
        prompts=("ignored",),
        windows=(2, 4),
        n_pairs=2,
        distance_grid=(1, 2),
        max_tokens=5,
        with_softmax=True,
    )
    assert row["status"] == "ok"
    assert row["softmax_decomposition"] is None
    assert "trainer does not expose" in row["softmax_note"]
    assert row["provenance"]["checkpoint_sha256"]
    assert row["provenance"]["memory_guard"]["checked"] is True
    assert row["collapse"]["n_heads"] == CONFIG["n_heads"]
    assert all(check["ok"] for check in row["registry_checks"])


def test_a_missing_checkpoint_is_one_error_row(tmp_path) -> None:
    payload = LC.run_campaign(
        {
            "schema": LC.REGISTRY_SCHEMA,
            "campaign": {"seed": 7, "windows": [2], "distance_grid": [1]},
            "models": [_entry(tmp_path / "absent.pt")],
        },
        model_ids=["local:tiny"],
        n_pairs=2,
        max_tokens=5,
    )
    assert payload["n_errors"] == 1
    assert payload["models"][0]["error_type"] == "FileNotFoundError"
    assert "has not produced it yet" in payload["models"][0]["error"]
