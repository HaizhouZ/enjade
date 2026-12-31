"""Interact with a cloth beside a stationary Franka Panda."""

import argparse
import logging
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from enjade import ShellMaterial, Simulation, SimulationCfg, SolverSettings
from enjade.api.viewer import Viewer, serve
from enjade.core.layout.body_model import BodyMode, rotation

from franka_cloth import ASSET, JOINT_NAMES, build, targets


def load_panda_visuals(mjcf, model):
    """Place the detailed Panda display meshes in the simulation's link frames."""
    import mujoco
    from yourdfpy import URDF

    source = mujoco.MjModel.from_xml_path(str(mjcf))
    urdf = URDF.load(str(ASSET), build_scene_graph=True, load_meshes=False)
    urdf.update_cfg(dict(zip(JOINT_NAMES, targets(0))))
    parts = defaultdict(list)
    for geom in range(source.ngeom):
        mesh = source.geom_dataid[geom]
        if (source.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
                or source.geom_contype[geom] or source.geom_conaffinity[geom]):
            continue

        link = source.body(source.geom_bodyid[geom]).name
        name = "panda_" + link.replace("_finger", "finger")
        if name not in model.body_names:
            continue
        owner = model.body_id(name)
        body = model.bodies[owner]
        frame = urdf.get_transform(name)
        v0, nv = source.mesh_vertadr[mesh], source.mesh_vertnum[mesh]
        f0, nf = source.mesh_faceadr[mesh], source.mesh_facenum[mesh]
        nodes = (source.mesh_vert[v0:v0 + nv] @ rotation(source.geom_quat[geom]).T
                 + source.geom_pos[geom])
        if link == "right_finger":
            # The Menagerie rotates the right finger's body frame by π.
            nodes *= (-1, -1, 1)
        vertices = (nodes @ frame[:3, :3].T + frame[:3, 3] - body.translation) @ rotation(body.quaternion)
        mat = source.geom_matid[geom]
        rgb = source.mat_rgba[mat, :3] if mat >= 0 else source.geom_rgba[geom, :3]
        color = tuple(np.rint(255 * rgb).astype(int).tolist())
        parts[owner, color].append((vertices.astype(np.float32), source.mesh_face[f0:f0 + nf]))

    if {body for body, _ in parts} != set(range(len(model.bodies))):
        raise ValueError("The Panda visual asset must cover every simulated body")
    visuals = []
    for (body, color), pieces in parts.items():
        vertices, faces = [], []
        offset = 0
        for nodes, triangles in pieces:
            vertices.append(nodes)
            faces.append(triangles + offset)
            offset += len(nodes)
        visuals.append((body, np.concatenate(vertices), np.concatenate(faces), color))
    return visuals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8087)
    parser.add_argument("--run", action="store_true", help="Start the simulation immediately")
    parser.add_argument("--visual-mjcf", type=Path, required=True,
                        help="MuJoCo Menagerie franka_emika_panda/panda.xml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # A softer, heavier demo fabric for interactive manipulation.
    fabric = ShellMaterial(
        young=1e5, poisson=0.3, thickness=0.0005, density=800,
        membrane_damping_time=0.002, bending_damping_time=0.01, bending_modulus=7.11e-7,
    )
    model, _ = build(grid=41, material=fabric)
    visuals = load_panda_visuals(args.visual_mjcf, model)
    for body in model.bodies:
        body.mode = BodyMode.STATIC
    model.joints.clear()
    model.data.excluded_body_pairs = np.array(
        list(combinations(range(len(model.bodies)), 2)), dtype=np.int32
    )
    model.validate()
    cfg = SimulationCfg(dt=1 / 120, sweeps=5, solver=SolverSettings(inner=10, linesearch=True, hybrid_dat_coordinates="unit"),
                        log_startup=True)
    sim = Simulation(model, cfg=cfg)
    logging.info("Cloth | %d vertices | %d triangles", model.soft_vertex_count, len(model.data.tri_indices))
    dat = sim.dat_report()
    logging.info("Hybrid DAT | %d local sweeps | %s", dat["intermediate_block_jacobi_sweeps"], dat["dat_solver"])
    with Viewer(sim, port=args.port, asynchronous=True, visual_meshes=visuals,
                iteration_controls=True, cloth_visual_detail=False,
                kinematic_cloth_drag=True) as viewer:
        viewer.server.scene.configure_default_lights(cast_shadow=False)
        if args.run:
            viewer.set_running(True)
        serve(viewer)


if __name__ == "__main__":
    main()
