"""Compare full GPU steps at matched free DOFs, retaining all MPM transfers.

The FEM fixture is a membrane contacting a triangle slab, not a liquid physics
oracle. Report topology/contact counts alongside timings: equal DOFs alone does
not imply equal sparse operators. Snapshot restoration and exports are outside
measured ranges. Use separate Nsight graph and node captures.
"""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]
import numpy as np
import trimesh
from profile_scenes import capture_operations

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.common import runtime as gpu
from vertex_lab.common.packing import snapshot_storages
from vertex_lab.model.body_model import BodyModel
from vertex_lab.model.scene import ContactSettings, Model
from vertex_lab.solver.runtime import Simulation


def fem_scene(nodes, pinned):
    # Raw test mesh input only; material/geometry preparation remains on device.
    width = int(np.ceil(np.sqrt(nodes)))
    positions = np.array(
        [[i % width * 0.01, i // width * 0.01, 0.001] for i in range(nodes)],
        dtype=np.float32,
    )
    triangles = []
    for i in range(nodes - width):
        if i % width != width - 1 and i + width + 1 < nodes:
            triangles.extend(((i, i + 1, i + width), (i + 1, i + width + 1, i + width)))
    mesh = trimesh.creation.box(extents=(0.6, 0.6, 0.04))
    floor = BodyModel(
        mesh.vertices,
        mesh.faces,
        1,
        np.eye(3),
        mode="static",
        translation=np.array((0.1, 0.1, -0.02)),
    )
    model = Model.mesh(
        positions,
        triangles,
        mass=0.001,
        membrane=(384.61538, 329.67033, 0),
        bending=(2.289377e-5, 0),
        pinned=np.arange(pinned),
        bodies=[floor],
        contact=ContactSettings(
            radius=0.0005,
            margin=0.005,
            friction=0,
            stiffness=1e4,
            beta=1e5,
            capacity=16384,
        ),
    )
    simulation = Simulation(
        [model],
        dt=1 / 240,
        sweeps=20,
        cache_capacity=131072,
        solver_options=SolverSettings(inner=5, residual_forwarding=False),
    )
    pcg = simulation.solvers[0].pcg
    return simulation, pcg


def counts(pcg, mpm):
    if mpm:
        grid, soft, nodes = map(int, pcg.integration.data.layout.numpy())
    else:
        grid, soft, nodes = 0, pcg.soft, pcg.nodes
    rows = pcg.operator.rows[: 4 * nodes].numpy().reshape(-1, 4)
    bounds = pcg.operator.bounds.numpy() // 3
    block_counts = np.array(
        [(rows[a:b, 1] - rows[a:b, 0]).sum() for a, b in zip(bounds[:-1], bounds[1:])]
    )
    inverse = pcg.operator.inverse[: 3 * nodes].numpy()
    free = 0
    for node in range(soft):
        free += int(np.count_nonzero(np.diag(inverse[3 * node : 3 * node + 3, :3])))
    for body in range(pcg.bodies):
        start = 3 * soft + 6 * body
        free += int(np.count_nonzero(np.diag(inverse[start : start + 6])))
    return dict(
        active_grid_nodes=grid,
        solver_node_blocks=nodes,
        free_dofs=free,
        matrix_blocks=int((rows[:, 1] - rows[:, 0]).sum()),
        contacts=int(pcg.batch.contact_slots.history._asdict()["control"].numpy()[0, 1]),
        pcg_ctas=pcg.blocks,
        pcg_cache_blocks=pcg.cache_blocks,
        max_cta_matrix_blocks=int(block_counts.max()),
        uncached_matrix_blocks=int(
            np.maximum(block_counts - pcg.cache_blocks, 0).sum()
        ),
    )


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--case", choices=("mpm", "fem"), required=True)
    parser.add_argument("--nodes", type=int, default=385)
    parser.add_argument("--pinned", type=int, default=24)
    parser.add_argument("--expected-free-dofs", type=int, default=1083)
    parser.add_argument("--prefix", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.case == "mpm":
        from mpm_liquid_bag import make_scene

        owner, bridge, *_ = make_scene()
        simulation, pcg = bridge.simulation, bridge.pcg
    else:
        owner, pcg = fem_scene(args.nodes, args.pinned)
        simulation = owner
    calls = []
    with capture_operations(calls):
        run = owner.capture_run()
    (args.output / "calls.json").write_text(json.dumps(calls, indent=2))
    run.launch(args.prefix)
    status = run.result()
    assert status["completed"] == args.prefix and not status["error"], status
    initial_counts = counts(pcg, args.case == "mpm")
    saved = snapshot_storages(simulation.capture_tensors() + [run.state, *run.tensors])
    gpu.synchronize()
    gpu.profiler(True)
    statuses = []
    for repeat in range(args.repeats):
        for destination, source in saved:
            destination.copy_(source)
        gpu.synchronize()
        with gpu.trace(f"measure/{args.case}/{repeat}"):
            run.launch(1)
            gpu.synchronize()
        status = run.result()
        statuses.append(status)
        assert status["completed"] == args.prefix + 1 and not status["error"], status
    final_counts = counts(pcg, args.case == "mpm")
    assert final_counts["free_dofs"] == args.expected_free_dofs, final_counts
    result = dict(
        case=args.case,
        dt=1 / 240,
        outer=20,
        inner=5,
        rf=False,
        prefix=args.prefix,
        repeats=args.repeats,
        initial=initial_counts,
        final=final_counts,
        statuses=statuses,
        comparison="Equal free DOFs; different material/contact topology, not a physics equivalence test",
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2))
    gpu.profiler(False)
    print({k: v for k, v in result.items() if k != "statuses"}, flush=True)


if __name__ == "__main__":
    main()
