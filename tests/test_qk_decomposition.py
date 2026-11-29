"""Exactness and rank checks for the matrix-level QK decomposition."""

from __future__ import annotations

import numpy as np
import pytest

from rope_attribution.experiments import pair_terms
from rope_attribution.qk_decomposition import (
    evaluation_matrix,
    frequency_support,
    qk_form,
    qk_terms,
    rotation_matrix,
    sampling_diagnosis,
    score_from_terms,
)


def _random_case(dim: int = 8, n_pairs: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    w_q = rng.standard_normal((dim, dim))
    w_k = rng.standard_normal((dim, dim))
    freqs = np.array([0.7, 1.9][:n_pairs], dtype=np.float64)
    return w_q, w_k, freqs


def test_qk_form_matches_the_block_rotation():
    w_q, w_k, freqs = _random_case()
    terms = qk_terms(w_q, w_k, freqs)
    for delta in (0.0, 1.0, 3.7, 64.0, 511.5):
        want = w_q.T @ rotation_matrix(8, freqs, delta) @ w_k
        got = qk_form(terms, delta)
        assert np.abs(got - want).max() < 1e-13


def test_score_matches_brute_force_and_pair_terms():
    w_q, w_k, freqs = _random_case(seed=3)
    terms = qk_terms(w_q, w_k, freqs)
    rng = np.random.default_rng(4)
    x = rng.standard_normal(8)
    y = rng.standard_normal(8)
    q_hat, k_hat = w_q @ x, w_k @ y
    rope_dim = 2 * freqs.size
    for delta in (0.0, 2.0, 17.0, 250.0):
        want = float(q_hat @ (rotation_matrix(8, freqs, delta) @ k_hat))
        got = score_from_terms(terms, x, y, delta)
        assert abs(got - want) < 1e-12
        per_pair = pair_terms(
            q_hat[:rope_dim], k_hat[:rope_dim], freqs, delta
        ).contributions().sum()
        tail = float(q_hat[rope_dim:] @ k_hat[rope_dim:])
        assert abs(got - (per_pair + tail)) < 1e-12


def test_matrix_coefficients_are_the_pair_coefficients():
    w_q, w_k, freqs = _random_case(seed=5)
    terms = qk_terms(w_q, w_k, freqs)
    rng = np.random.default_rng(6)
    x = rng.standard_normal(8)
    y = rng.standard_normal(8)
    rope_dim = 2 * freqs.size
    pair = pair_terms((w_q @ x)[:rope_dim], (w_k @ y)[:rope_dim], freqs, 0)
    for i in range(freqs.size):
        assert abs(x @ terms["cos"][i] @ y - pair.aligned[i]) < 1e-12
        assert abs(x @ terms["sin"][i] @ y - pair.crossed[i]) < 1e-12


def test_rank_bound_is_two_per_pair():
    rng = np.random.default_rng(7)
    w_q = rng.standard_normal((6, 6))
    w_k = rng.standard_normal((6, 6))
    freqs = np.array([0.3, 1.1, 2.7])
    terms = qk_terms(w_q, w_k, freqs)
    for i in range(freqs.size):
        assert np.linalg.matrix_rank(terms["cos"][i]) <= 2
        assert np.linalg.matrix_rank(terms["sin"][i]) <= 2
        assert np.linalg.matrix_rank(terms["cos"][i]) == 2
        assert np.linalg.matrix_rank(terms["sin"][i]) == 2
    # full rotary width: the tail is the empty block
    assert terms["rope_dim"] == 6
    assert np.abs(terms["tail"]).max() == 0.0


def test_rectangular_projections_give_the_content_space_form():
    rng = np.random.default_rng(11)
    w_q = rng.standard_normal((8, 10))
    w_k = rng.standard_normal((8, 10))
    freqs = np.array([0.4, 1.6])
    terms = qk_terms(w_q, w_k, freqs)
    assert terms["out_dim"] == 8
    assert terms["dim"] == 10
    x = rng.standard_normal(10)
    y = rng.standard_normal(10)
    q_hat, k_hat = w_q @ x, w_k @ y
    for delta in (0.0, 5.0, 123.0):
        want = float(q_hat @ (rotation_matrix(8, freqs, delta) @ k_hat))
        got = score_from_terms(terms, x, y, delta)
        assert abs(got - want) < 1e-12
    for i in range(freqs.size):
        assert np.linalg.matrix_rank(terms["cos"][i]) <= 2
        assert np.linalg.matrix_rank(terms["sin"][i]) <= 2


def test_partial_rotary_leaves_a_tail_of_bounded_rank():
    rng = np.random.default_rng(8)
    w_q = rng.standard_normal((12, 12))
    w_k = rng.standard_normal((12, 12))
    freqs = np.array([0.5, 1.5])
    terms = qk_terms(w_q, w_k, freqs)
    assert terms["rope_dim"] == 4
    assert np.abs(terms["tail"]).max() > 0
    assert np.linalg.matrix_rank(terms["tail"]) <= 8


def test_frequency_support_reports_the_live_pairs():
    rng = np.random.default_rng(9)
    w_q = rng.standard_normal((8, 8))
    w_k = rng.standard_normal((8, 8))
    freqs = np.array([0.4, 1.2, 2.0])
    terms = qk_terms(w_q, w_k, freqs)
    assert frequency_support(terms) == [0, 1, 2]
    terms["cos"][1] = 0.0
    terms["sin"][1] = 0.0
    assert frequency_support(terms) == [0, 2]


def test_evaluation_matrix_has_one_column_per_degree_of_freedom():
    freqs = np.array([0.4, 1.2, 2.0])
    deltas = np.arange(1, 8, dtype=np.float64)
    matrix = evaluation_matrix(freqs, deltas)
    assert matrix.shape == (7, 7)
    assert np.allclose(matrix[:, 0], 1.0)
    assert np.allclose(matrix[:, 1], np.cos(0.4 * deltas))


def test_too_few_distances_leave_a_nonzero_profile_in_the_kernel():
    freqs = np.array([0.7, 1.3, 2.9])
    diagnosis = sampling_diagnosis(freqs, np.arange(1, 7, dtype=np.float64))
    assert diagnosis["dof"] == 7
    assert diagnosis["n_distances"] == 6
    assert diagnosis["rank"] == 6
    assert not diagnosis["injective"]
    assert diagnosis["null_profile"]["max_abs_on_grid"] < 1e-10
    assert diagnosis["null_profile"]["max_abs_off_grid"] > 1e-3
    assert diagnosis["null_profile"]["coefficient_norm"] > 0.1


def test_enough_distances_make_the_evaluation_injective():
    freqs = np.array([0.7, 1.3, 2.9])
    diagnosis = sampling_diagnosis(freqs, np.arange(1, 8, dtype=np.float64))
    assert diagnosis["dof"] == 7
    assert diagnosis["rank"] == 7
    assert diagnosis["injective"]
    assert "null_profile" not in diagnosis


def test_duplicate_distances_are_refused():
    with pytest.raises(ValueError, match="distinct"):
        sampling_diagnosis(np.array([0.7]), np.array([1.0, 1.0]))


def test_rotary_width_wider_than_the_head_is_refused():
    with pytest.raises(ValueError, match="exceeds"):
        qk_terms(np.eye(4), np.eye(4), np.array([0.5, 1.5, 2.5]))


def test_factors_agree_with_the_full_matrices():
    from rope_attribution.qk_decomposition import (
        pair_rank,
        qk_factors,
        score_from_factors,
        tail_rank,
    )

    rng = np.random.default_rng(12)
    w_q = rng.standard_normal((8, 10))
    w_k = rng.standard_normal((8, 10))
    freqs = np.array([0.4, 1.6])
    terms = qk_terms(w_q, w_k, freqs)
    factors = qk_factors(w_q, w_k, freqs)
    x = rng.standard_normal(10)
    y = rng.standard_normal(10)
    for delta in (0.0, 3.0, 200.0):
        assert abs(
            score_from_factors(factors, x, y, delta)
            - score_from_terms(terms, x, y, delta)
        ) < 1e-12
    for i in range(freqs.size):
        assert pair_rank(factors, i, "cos") == np.linalg.matrix_rank(terms["cos"][i])
        assert pair_rank(factors, i, "sin") == np.linalg.matrix_rank(terms["sin"][i])
    assert tail_rank(factors) <= 4
    assert tail_rank(qk_factors(w_q[:4], w_k[:4], np.array([0.4, 1.6]))) == 0

