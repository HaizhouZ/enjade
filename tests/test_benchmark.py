"""A speedup in another workload cannot mask a local regression."""

import csv
from pathlib import Path

import pytest

from experiments.contact.benchmark import check_results


def test_per_case_guard(tmp_path: Path):
    summary = tmp_path / "summary.csv"

    def check(percent: float, same: bool = True):
        with summary.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "scene", "worlds", "early", "change_pct", "matches"])
            w.writerow(["pe", "press4", 1, True, percent, same])
            w.writerow(["g1-same-512", "g1", 512, True, 69, True])
        check_results(summary, {"pe", "g1-same-512"}, 3)

    check(100 * (97 / 100 - 1))
    with pytest.raises(SystemExit, match="regression"):
        check(-3.1)
    with pytest.raises(SystemExit, match="press4"):
        check(1, same=False)
    with pytest.raises(SystemExit, match="Incomplete"):
        check_results(summary, {"pe", "g1-same-512", "8e"}, None)


def test_diagnostic_schema_preserves_solver_comparison():
    from experiments.contact.benchmark import diagnostic_signature

    old = {"pcg": {"inner": 10}}
    new = {**old, "contact_models": {"vt": "candidate"}}
    before, _ = diagnostic_signature([old])
    after, change = diagnostic_signature([new], before)
    assert after != before and change == "+contact_models"
    for other in (old, {**new, "contact_models": {}}, {**new, "pcg": {"inner": 5}}):
        current, change = diagnostic_signature([other], after)
        assert current != after and not change
    assert not diagnostic_signature([{**new, "pcg": {"inner": 5}}], before)[1]
