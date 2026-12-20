"""A speedup in another workload cannot mask a local regression."""
import csv

import pytest

from experiments.contact.benchmark import check_results


def test_per_case_guard(tmp_path):
    summary = tmp_path / "summary.csv"

    def check(percent, same=True):
        with summary.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "scene", "worlds", "early", "change_pct", "matches"])
            w.writerow(["pe", "press4", 1, True, percent, same])
            w.writerow(["g1-same-512", "g1", 512, True, 69, True])
        check_results(summary, {"pe", "g1-same-512"}, 3)

    check(-3)
    with pytest.raises(SystemExit, match="regression"):
        check(-3.1)
    with pytest.raises(SystemExit, match="press4"):
        check(1, same=False)
    with pytest.raises(SystemExit, match="Incomplete"):
        check_results(summary, {"pe", "g1-same-512", "8e"}, None)
