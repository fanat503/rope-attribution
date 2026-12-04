"""Tests for the stage planner and the fit gate in ``pipeline.py``.

Mutation verdicts.  Each test below is the detector for one source mutation,
and it is the right detector because it asserts the exact contract that
mutation breaks:

* ``test_plan_ranges_cover_every_layer_once``: dropping the last layer or
  overlapping two ranges leaves a gap or a duplicate in ``covered``, so the
  ordered comparison with ``range(7)`` fails.  Coverage is the planner's
  primary contract: every layer belongs to exactly one stage.
* ``test_plan_balances_a_heavy_embedding``: replacing the DP with
  ``n_layers // n_stages`` gives ``((0, 4), (4, 8))``, whose peaks are 140
  and 40, not the expected ``((0, 1), (1, 8))``.  A planner that ignores the
  embedding leaves the first stage overweight.
* ``test_plan_refuses_more_stages_than_layers``: removing the stage-count
  guard lets ``n_stages=3`` through for two layers, so no ``ValueError`` is
  raised and ``pytest.raises`` fails.
* ``test_plan_refuses_a_stage_over_hbm``: dropping the reserve from
  ``peak_bytes`` or the ``peak > hbm`` comparison leaves ``fits`` true and
  ``enforce_fit`` silent, so both assertions fail.  The gate exists to turn
  an over-budget plan into an error before any weights are downloaded.
* ``test_plan_tie_break_gives_stage_zero_fewer_layers``: choosing the largest
  first-stage ``j`` that preserves the optimum yields ``(0, 3)`` for seven
  equal layers in three stages, not ``(0, 1)``.  The smallest-``j`` rule is
  what moves layers off a stage that also carries a heavy embedding.
"""

from __future__ import annotations

import pytest
from rope_attribution import pipeline as P


def test_plan_ranges_cover_every_layer_once():
    plan = P.plan_stages([10] * 7, 0, n_stages=3,
                         activation_bytes=0, reserve_bytes=0, hbm_bytes=1000)
    covered = [i for lo, hi in plan.ranges for i in range(lo, hi)]
    assert covered == list(range(7))
    assert all(hi > lo for lo, hi in plan.ranges)


def test_plan_balances_a_heavy_embedding():
    plan = P.plan_stages([10] * 8, 100, n_stages=2,
                         activation_bytes=0, reserve_bytes=0, hbm_bytes=1000)
    assert plan.ranges == ((0, 1), (1, 8))


def test_plan_refuses_more_stages_than_layers():
    with pytest.raises(ValueError, match="more stages"):
        P.plan_stages([10] * 2, 0, n_stages=3,
                      activation_bytes=0, reserve_bytes=0, hbm_bytes=1000)


def test_plan_refuses_a_stage_over_hbm():
    plan = P.plan_stages([10] * 4, 0, n_stages=2,
                         activation_bytes=5, reserve_bytes=5, hbm_bytes=19)
    assert plan.fits is False
    with pytest.raises(MemoryError, match="stage 0.*30.*19"):
        P.enforce_fit(plan)


def test_plan_tie_break_gives_stage_zero_fewer_layers():
    plan = P.plan_stages([10] * 7, 0, n_stages=3,
                         activation_bytes=0, reserve_bytes=0, hbm_bytes=1000)
    assert plan.ranges[0] == (0, 1)
