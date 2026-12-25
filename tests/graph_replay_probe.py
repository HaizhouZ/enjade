"""Opt-in fixed-budget replay comparison for the mesh fracture regressions.

Pass -p graph_replay_probe and add tests to PYTHONPATH. Archive runs are
separate from memcheck runs so per-step readback cannot mask an async fault.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import enjade
from enjade import Simulation
from enjade.aot.dispatch import artifact_directory, runtime_library
from enjade.common import runtime as gpu
from enjade.solver._schedule.policy import RigidSchedule


def pytest_addoption(parser):
    parser.addoption(
        "--mesh-replay",
        choices=["native", "inline", "serial", "eager"],
        default="native",
    )
    parser.addoption("--mesh-track", type=Path)


def _fingerprint():
    root = Path(enjade.__file__).resolve().parent
    native = artifact_directory().resolve().parent
    if runtime_library().directory.resolve() != native / "artifacts":
        raise RuntimeError("Unexpected AOT directory")
    return {
        str(f.relative_to(base)): hashlib.sha256(f.read_bytes()).hexdigest()
        for base, files in (
            (root, root.rglob("*.py")),
            (native, [*native.glob("*.so"), *native.glob("*/manifest.json")]),
        )
        for f in sorted(files)
    }


def pytest_configure(config):
    mode = config.getoption("--mesh-replay")
    track = config.getoption("--mesh-track")
    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)

    if mode == "inline":
        # Expand only fixed-budget outer loops, keeping the terminal solve.
        patch.setattr(
            RigidSchedule, "inline", lambda self, count, adaptive: not adaptive
        )
    elif mode == "serial":

        def serial(left, right):
            left()
            right()

        patch.setattr(gpu, "independent", serial)
    elif mode == "eager":

        def prepare_only(sim):
            if sim.graph is not None or sim.pcg_options.outer_speed is not None:
                raise ValueError("Eager comparison requires an uncaptured fixed budget")
            sim._execution.prepare()

        patch.setattr(Simulation, "enable_graph", prepare_only)
    if track is None:
        return
    track.mkdir()
    states = {}
    step = Simulation.step

    def record(sim):
        i = len(states) // 5
        result = step(sim)
        if (sim.graph is None) != (mode == "eager"):
            raise RuntimeError("Unexpected graph mode")
        w = sim.world
        states[f"q{i}"] = w.positions()
        states[f"v{i}"] = w.velocities()
        states[f"status{i}"] = sim._status.numpy()
        states[f"iterations{i}"] = np.array([sim.sweeps, sim.pcg_options.inner])
        states[f"flags{i}"] = w.model.data.particle_flags.numpy()
        return result

    def save():
        (track / "build.json").write_text(json.dumps(_fingerprint(), indent=2))
        np.savez(track / "states.npz", **states)

    config.add_cleanup(save)
    patch.setattr(Simulation, "step", record)


def compare(control, *others):
    expected = (control / "build.json").read_bytes()
    with np.load(control / "states.npz") as f:
        reference = dict(f)
    assert reference and all(np.isfinite(a).all() for a in reference.values())
    for folder in others:
        assert (folder / "build.json").read_bytes() == expected
        with np.load(folder / "states.npz") as f:
            assert set(f.files) == set(reference)
            for k, a in reference.items():
                np.testing.assert_array_equal(f[k], a, err_msg=f"{folder} {k}")
        print(folder, len(reference) // 5, "identical steps")


if __name__ == "__main__":
    import sys

    compare(*map(Path, sys.argv[1:]))
