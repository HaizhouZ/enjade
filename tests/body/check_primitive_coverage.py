"""Exhaustive near-pair oracle for the existing shape/triangle/point search."""

# ruff: noqa: E402
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/body"]
import numpy as np
from check_rigid import box

from vertex_lab.common.fields import Field
from vertex_lab.model.scene import Model
from vertex_lab.model.primitive import Primitive
from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.solver.runtime import Simulation


def main():
    centers = np.array(
        [[0, 0, 0.021], [0.041, 0, 0.021], [0.4, 0, 0.021], [0.8, 0, 1.021]]
    )
    bodies = []
    for center in centers:
        b = box(center=center)
        b.primitives = [Primitive.sphere(0.02)]
        bodies.append(b)
    q = np.array([[-2, -2, 0], [2, -2, 0], [0, 2, 0], [0.8, 0, 1]], np.float32)
    model = Model.mesh(q, [[0, 1, 2]], pinned=[0, 1, 2, 3], bodies=bodies)
    model.contact.capacity = 256
    sim = Simulation(
        [model.clone() for _ in range(8)],
        dt=1 / 120,
        sweeps=3,
        gravity=(0, 0, 0),
        cache_capacity=4096,
        solver_options=SolverSettings(inner=5, residual_forwarding=True),
    )
    sim.enable_graph()
    sim.step()
    # All bodies lie over the large triangle's interior, far from its vertices.
    expected = {(a, -1) for a in range(3)}
    threshold = sim.worlds[0].settings.numpy().reshape(-1)[1]
    for a in range(4):
        for b in range(a + 1, 4):
            if np.linalg.norm(centers[a] - centers[b]) - 0.04 < threshold:
                expected.add((a, b))
        if np.linalg.norm(centers[a] - q[3]) - 0.02 < threshold:
            expected.add((a, -1 - 1 - 3))
    counts = []
    for world in sim.worlds:
        contacts = world.contact_snapshot()
        keys = contacts["keys"]
        integer = world.integers.numpy()
        meta = int(integer[Field.contact_features])
        edge_base, face_base, shape_base = map(int, integer[meta : meta + 3])
        got = set()
        for left, right in keys:
            if left >= shape_base:
                other = (
                    right - shape_base
                    if right >= shape_base
                    else -1 - (right - face_base)
                    if right >= face_base
                    else -2 - right
                )
                got.add((int(left - shape_base), int(other)))
        assert got == expected, (got, expected)
        counts.append(len(keys))
    # The existing slot must retire after separation and be born again on return.
    bs = [box("kinematic", center=(0, 0, 0.041)), box("static", center=(0, 0, 0))]
    for b in bs:
        b.primitives = [Primitive.sphere(0.02)]
    cycle_model = Model.mesh([], bodies=bs)
    cycle_model.contact.capacity = 256
    cycle = Simulation(
        [cycle_model], dt=1 / 120, sweeps=10, gravity=(0, 0, 0), cache_capacity=4096,
        solver_options=SolverSettings(inner=5, residual_forwarding=True),
    )
    cycle.enable_graph()
    for _ in range(2):
        cycle.step()
    assert len(cycle.worlds[0].contact_snapshot()["keys"]) == 1
    cycle.worlds[0].set_body_target(0, [0, 0, 0.3], [1, 0, 0, 0])
    for _ in range(10):
        cycle.step()
    assert len(cycle.worlds[0].contact_snapshot()["keys"]) == 0
    cycle.worlds[0].set_body_target(0, [0, 0, 0.041], [1, 0, 0, 0])
    for _ in range(5):
        cycle.step()
    assert len(cycle.worlds[0].contact_snapshot()["keys"]) == 1
    failures = []
    for capacity, separation, expected_status in (
        (1, 0.041, 1),
        (256, 0.01, 32),
    ):
        bs = [box(center=(0, 0, 0.4)), box("static", center=(0, 0, 0.4 + separation))]
        if capacity == 1:
            bs.append(box("static", center=(0, 0, 0.4 - separation)))
        for b in bs:
            b.primitives = [Primitive.sphere(0.02)]
        invalid = Model.mesh([], bodies=bs)
        invalid.contact.capacity = capacity
        rejected = Simulation(
            [invalid], dt=1 / 120, sweeps=1, gravity=(0, 0, 0), cache_capacity=4096,
            solver_options=SolverSettings(inner=5, residual_forwarding=True),
        )
        try:
            rejected.step()
        except RuntimeError as error:
            status = int(rejected.runtime_batches[0].integration.status.numpy()[0, 2])
            assert status & expected_status, (status, error)
            failures.append(str(error))
        else:
            raise AssertionError("Invalid geometry/capacity was silently accepted")
    result = dict(
        status="pass",
        explicit_failures=failures,
        retire_and_rebirth=True,
        worlds=8,
        pairs_per_world=len(expected),
        contact_counts=counts,
        triangle_interior=True,
        standalone_vertex=True,
    )
    p = Path("results/primitive-geometry-attempt/coverage.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    main()
