"""The fixed native contact baseline. No experimental algorithm selection."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, help="Saved model with a SHA-256 JSON sidecar")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results/contact-checks"):
        parser.error("Output must be a new directory under results/contact-checks")
    if output.exists():
        parser.error("Refusing to overwrite an existing run")
    os.environ["VERTEX_NATIVE_DIR"] = str(ROOT / "build/native")
    os.environ["VERTEX_KERNEL_LIBRARY"] = str(ROOT / "build/native/artifacts")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "src"))

    import json
    import hashlib
    import numpy as np
    from evidence import ExperimentRecord
    from vertex_lab.model.scene import Model
    from vertex_lab.solver.runtime import Simulation, SolverSettings

    fixture = args.fixture or Path(__file__).with_name("fixtures") / "curved-split.npz"
    metadata = json.loads(fixture.with_suffix(".json").read_text())
    if hashlib.sha256(fixture.read_bytes()).hexdigest() != metadata["sha256"]:
        raise RuntimeError("Baseline fixture changed")
    output.mkdir(parents=True, exist_ok=False)
    expected = None
    previous = None
    with ExperimentRecord(output, [fixture, fixture.with_suffix(".json")]) as record:
        for repeat in (1, 2):
            model = Model.load(fixture)
            if model.contact.reference_area != 0:
                raise RuntimeError("Native baseline must not enable area weighting")
            simulation = Simulation(
                [model], dt=.01, sweeps=5, substeps=1,
                gravity=(0, 0, -9.81), cache_capacity=262144,
                solver_options=SolverSettings(
                    inner=10, residual_forwarding=True, linesearch=False,
                    dat_max_passes=2, affine_bodies=False, joint_dat=False,
                ),
            )
            simulation.graph = None
            expected = record.case(f"native-{repeat}", simulation, fixture, expected=expected)
            positions = [simulation.worlds[0].positions().copy()]
            try:
                for _ in range(200):
                    simulation.step()
                    q = simulation.worlds[0].positions().copy()
                    if not np.isfinite(q).all():
                        raise RuntimeError("Nonfinite baseline trajectory")
                    positions.append(q)
            finally:
                np.savez_compressed(output / f"native-{repeat}.npz", q=np.asarray(positions))
            trajectory = np.asarray(positions)
            if previous is not None and not np.array_equal(previous, trajectory):
                raise RuntimeError("Native repeats differ; comparison is not accepted")
            previous = trajectory
        (output / "summary.json").write_text(json.dumps(dict(
            frames=200, repeats=2, bitwise_equal=True,
            stability_accepted=False,
            note="Repeatability check only; not vibration or Franka acceptance.",
        ), indent=2) + "\n")
    print(output / "summary.json")


if __name__ == "__main__":
    main()
