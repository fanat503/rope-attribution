"""The committed QK-decomposition artifact, checked against the paper.

``tests/test_qk_decomposition.py`` pins the algebra. This file pins the
*measurement*: it reads ``results/qk_decomposition.json`` and asks whether the
three canonical checkpoints obey the rank bound, whether the reconstruction is
at the float64 floor, and whether a grid below ``2n + 1`` distances really
leaves a nonzero profile in the kernel.

Mutation verdicts
-----------------
* ``test_the_artifact_is_clean_and_covers_the_canonical_checkpoints`` fails if a
  checkpoint is dropped, a row errors, or the artifact is written from a dirty
  tree.
* ``test_select_models_is_explicit_about_the_flat_boundary`` fails if the
  default set is derived from ``status == "baseline"`` (the 410M promotion would
  then pull a fourth row into an artifact whose paper claim is 558), if an
  explicit request bypasses the adapter check, or if a duplicate id is accepted
  and would double-count one checkpoint in ``sum(heads)``.
* ``test_the_rank_bound_holds_on_every_measured_head`` fails if the pair
  projector is applied to the wrong channels; the rank then exceeds two.
* ``test_the_reconstruction_is_at_the_float64_floor`` fails if the sine term
  drops ``J`` or the tail is added twice.
* ``test_a_short_grid_leaves_a_nonzero_profile_in_the_kernel`` fails if the
  degrees of freedom are computed as ``2n`` instead of ``2n + 1``, or if the
  null vector is taken from the wrong singular direction.
* ``test_the_paper_formula_is_the_artifact_count`` fails if the paper's
  ``2h+1`` and the artifact's ``dof`` drift apart.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from rope_attribution import qk_decomposition as QD
from test_paper_claims import literal

REPO = Path(__file__).resolve().parent.parent
ARTIFACT = REPO / "results" / "qk_decomposition.json"
REGISTRY = REPO / "configs" / "models.json"


@pytest.fixture(scope="module")
def artifact() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def _models(artifact: dict) -> dict[str, dict]:
    return {row["id"]: row for row in artifact["models"]}


def test_the_artifact_is_clean_and_covers_the_canonical_checkpoints(
    artifact: dict,
) -> None:
    assert artifact["schema"] == "rope_attribution/qk_decomposition/v1"
    assert artifact["git"]["dirty"] is False
    assert len(artifact["git"]["commit"]) == 40
    assert set(_models(artifact)) == set(QD.CANONICAL)
    assert sum(int(row["heads"]) for row in artifact["models"]) == 558


def test_select_models_is_explicit_about_the_flat_boundary() -> None:
    """The default set is frozen; an explicit request still has to be flat.

    Mutation verdict: fails if the default is derived from
    ``status == "baseline"`` (the 410M promotion would then pull a fourth row
    into an artifact whose paper claim is 558), if an explicit request bypasses
    the adapter check, or if a duplicate id is accepted and would double-count
    one checkpoint in ``sum(heads)``.
    """
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    entries = registry["models"]

    default = QD.select_models(registry)
    assert [entry["id"] for entry in default] == list(QD.CANONICAL)

    # A flat row that is not a baseline must still be requestable by name:
    # that is the measure-before-promotion path.
    requestable = [
        entry["id"]
        for entry in entries
        if entry.get("adapter") == "flat" and entry.get("status") != "baseline"
    ]
    assert requestable, "the registry has no flat non-baseline row to request"
    chosen = QD.select_models(registry, requestable[:1])
    assert [entry["id"] for entry in chosen] == requestable[:1]

    # A nested text tower is a different measurement, not a slower one.
    nested = [entry["id"] for entry in entries if entry.get("adapter") != "flat"]
    assert nested, "the registry has no non-flat row to reject"
    with pytest.raises(ValueError, match="not flat"):
        QD.select_models(registry, nested[:1])

    with pytest.raises(ValueError, match="no entry"):
        QD.select_models(registry, ["no/such-checkpoint"])
    with pytest.raises(ValueError, match="duplicate"):
        QD.select_models(registry, [QD.CANONICAL[0], QD.CANONICAL[0]])
    with pytest.raises(ValueError, match="no checkpoints"):
        QD.select_models(registry, [])


def test_every_row_is_pinned_to_its_registry_revision(artifact: dict) -> None:
    registry = {
        entry["id"]: entry
        for entry in json.loads(REGISTRY.read_text(encoding="utf-8"))["models"]
    }
    for row in artifact["models"]:
        assert row["revision"] == registry[row["id"]]["revision"]
        assert row["dof"] == 2 * row["n_pairs"] + 1


def test_the_rank_bound_holds_on_every_measured_head(artifact: dict) -> None:
    for row in artifact["models"]:
        assert row["max_rank_cos"] <= 2
        assert row["max_rank_sin"] <= 2
        # The tail is the unrotated width: 64 - 16 = 48 on Pythia, empty
        # elsewhere.  A nonzero tail on a full-RoPE model means the pair
        # projector was applied to the wrong channels.
        if row["rope_dim"] == row["head_dim"]:
            assert row["max_rank_tail"] == 0
        else:
            assert row["max_rank_tail"] == row["head_dim"] - row["rope_dim"]


def test_the_reconstruction_is_at_the_float64_floor(artifact: dict) -> None:
    for row in artifact["models"]:
        assert row["max_reconstruction_residual"] < 1e-10


def test_a_short_grid_leaves_a_nonzero_profile_in_the_kernel(artifact: dict) -> None:
    for row in artifact["models"]:
        sampling = row["sampling"]
        assert sampling["dof"] == row["dof"]
        assert sampling["n_distances"] < sampling["dof"]
        assert sampling["rank"] == sampling["n_distances"]
        assert not sampling["injective"]
        profile = sampling["null_profile"]
        assert profile["max_abs_on_grid"] < 1e-12
        assert profile["max_abs_off_grid"] > 1e-3
        assert profile["coefficient_norm"] > 0.1


def test_the_paper_formula_is_the_artifact_count(artifact: dict) -> None:
    pythia = _models(artifact)["EleutherAI/pythia-160m"]
    assert int(literal("qk_dof")) == pythia["dof"] - 2 * pythia["n_pairs"]
    assert int(literal("qk_tail_rank")) == 2
