"""Reject membrane repairs that recover grasp by restoring pre-contact energy growth.

Consumes saved same-input experiments; does not run or modify the solver.
The grasp bounds are historical regression bounds, not constitutive limits.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("candidate", type=Path, help="Contains run/ and precontact/")
    args = p.parse_args()
    root = Path("results/franka-fixture-attribution")
    reference = root / "replay-9b72057"
    candidate = args.candidate / "run"
    for fixture, run in (
        (reference, candidate),
        (Path("results/two-gripper-tangent-final"), args.candidate / "precontact"),
    ):
        source_model = np.load(fixture / "model.npz")
        run_model = np.load(run / "model.npz")
        assert set(source_model.files) == set(run_model.files)
        for key in source_model.files:
            np.testing.assert_array_equal(source_model[key], run_model[key])
        source_q = np.load(fixture / "trajectory.npz")
        run_q = np.load(run / "trajectory.npz")
        np.testing.assert_array_equal(run_q["q"][0], source_q["q"][0])
        np.testing.assert_array_equal(run_q["dt"], source_q["dt"])
        np.testing.assert_array_equal(
            run_q["control"],
            source_q["control"][: len(run_q["control"])],
        )
    old = json.loads((reference / "strain-summary.json").read_text())
    strain = json.loads((candidate / "strain-summary.json").read_text())
    grasp = json.loads((candidate / "report.json").read_text())
    precontact = json.loads((args.candidate / "precontact/report.json").read_text())
    m = np.load(args.candidate / "precontact/model.npz")
    # SI saved fixture, no initial velocity, initially flat and above the plane.
    count = int(m["tri_indices"].max()) + 1
    initial_gravitational_J = float(
        np.sum(m["particle_mass"][:count].astype(float) * 9.81 * m["rest"][:count, 2])
    )
    checks = dict(
        identical_inputs=True,
        full_grasp=grasp["frames"] == 204 and grasp["grasp_passed"],
        historical_peak_shape=strain["peak_stretch"] <= old["peak_stretch"] * 1.01,
        historical_p99_shape=strain["max_p99"] <= old["max_p99"] * 1.01,
        historical_deformed_area=(
            strain["max_area_above10pct"] <= old["max_area_above10pct"] + 0.001
        ),
        precontact_energy=(
            precontact["frames"] >= 25
            and precontact["max_membrane_J"] <= initial_gravitational_J
        ),
    )
    report = dict(
        passed=all(checks.values()),
        checks=checks,
        initial_gravitational_J=initial_gravitational_J,
        max_precontact_membrane_J=precontact["max_membrane_J"],
        note="Energy check rejects a known failure; passing it alone does not prove physical correctness.",
    )
    (args.candidate / "repair-gates.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
