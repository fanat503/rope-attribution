"""Compare a fresh campaign artifact with the committed one.

CI cannot assert byte identity: the artifact records the hostname, the git
commit and the platform, and float32 BLAS reductions differ in the last bits
between machines.  What it can assert is that the *measurement* reproduced:
same models, same windows, same grid, same head counts, and every headline
number within a tolerance far below the paper's decision boundaries.

The tolerance is deliberately tighter than the paper's one-percentage-point H2
band (``docs/LAW_CAMPAIGN.md``) but looser than float32 noise.  A drift that
would change a table or a figure fails; a host-specific last-bit difference
does not.

Usage::

    python scripts/check_campaign_drift.py results/law_campaign.json fresh.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA = "rope_attribution/law_campaign/v1"

#: Headline values are rates and relative errors.  A 0.5% relative move is far
#: above float32 reduction noise (measured at ~1e-4 relative between hosts) and
#: far below the 1pp H2 band.
RTOL = 5e-3
ATOL = 1e-4

HEADLINE_FIELDS = (
    "channel_rel_mean_median_4096",
    "channel_rel_minimax_median_4096",
    "score_rel_median_4096",
    "past_threshold_fraction_4096",
    "sign_flip_fraction_pooled",
    "rel_err_median",
    "softmax_log_odds_residual_max",
    "softmax_centered_gradient_residual_max",
    "softmax_participation_ratio_mean",
)

CAMPAIGN_FIELDS = (
    "seed",
    "windows",
    "distance_grid",
    "n_pairs",
    "max_tokens",
    "softmax_max_tokens",
    "with_softmax",
)


def _rows(payload: dict) -> dict[str, dict]:
    return {
        row.get("provenance", {}).get("model_id"): row
        for row in payload.get("models", [])
    }


def _close(expected: Any, actual: Any) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=RTOL, abs_tol=ATOL)
    return expected == actual


def compare(expected: dict, actual: dict) -> list[dict]:
    """Every field that disagrees, as rows a CI log can print."""
    failures: list[dict] = []
    if expected.get("schema") != SCHEMA:
        raise ValueError(
            f"committed artifact schema is {expected.get('schema')!r}, expected {SCHEMA!r}"
        )
    if actual.get("schema") != SCHEMA:
        raise ValueError(
            f"fresh artifact schema is {actual.get('schema')!r}, expected {SCHEMA!r}"
        )
    for field in CAMPAIGN_FIELDS:
        want = expected.get("campaign", {}).get(field)
        got = actual.get("campaign", {}).get(field)
        if want != got:
            failures.append(
                {"scope": "campaign", "field": field, "expected": want, "actual": got}
            )
    want_rows = _rows(expected)
    got_rows = _rows(actual)
    if set(want_rows) != set(got_rows):
        failures.append(
            {
                "scope": "models",
                "field": "model_ids",
                "expected": sorted(want_rows),
                "actual": sorted(got_rows),
            }
        )
    for model_id in sorted(set(want_rows) & set(got_rows)):
        want = want_rows[model_id]
        got = got_rows[model_id]
        if want.get("status") != "ok" or got.get("status") != "ok":
            failures.append(
                {
                    "scope": model_id,
                    "field": "status",
                    "expected": want.get("status"),
                    "actual": got.get("status"),
                }
            )
            continue
        for field in ("n_heads", "n_pair_rows", "n_score_rows"):
            want_value = want.get("collapse", {}).get(field)
            got_value = got.get("collapse", {}).get(field)
            if want_value != got_value:
                failures.append(
                    {
                        "scope": model_id,
                        "field": f"collapse.{field}",
                        "expected": want_value,
                        "actual": got_value,
                    }
                )
        for field in HEADLINE_FIELDS:
            want_value = want.get("headline", {}).get(field)
            got_value = got.get("headline", {}).get(field)
            if not _close(want_value, got_value):
                failures.append(
                    {
                        "scope": model_id,
                        "field": f"headline.{field}",
                        "expected": want_value,
                        "actual": got_value,
                    }
                )
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("committed", type=Path)
    parser.add_argument("fresh", type=Path)
    args = parser.parse_args(argv)
    expected = json.loads(args.committed.read_text(encoding="utf-8"))
    actual = json.loads(args.fresh.read_text(encoding="utf-8"))
    failures = compare(expected, actual)
    if failures:
        print(json.dumps(failures, indent=2, sort_keys=True))
        print(f"DRIFT: {len(failures)} field(s) differ", file=sys.stderr)
        return 1
    print("DRIFT: none")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
