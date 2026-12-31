"""Run an interactive G1 drop from a saved EnJade model."""

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from enjade import Model, Simulation, SimulationCfg, SolverSettings
from enjade.api.viewer import Viewer, serve


def load_visual_meshes(path, model):
    """Read MJCF visual geoms into EnJade's body-local frames."""
    import mujoco
    from enjade.core.layout.body_model import rotation

    source = mujoco.MjModel.from_xml_path(str(path))
    # In the drop model each child joint origin is its link origin.
    centers = {joint.child: -joint.child_position for joint in model.joints}
    meshes = []
    for geom in range(source.ngeom):
        mesh = source.geom_dataid[geom]
        if (source.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH
                or source.geom_contype[geom] or source.geom_conaffinity[geom]):
            continue
        link = source.geom_bodyid[geom]
        name = source.body(link).name
        if name not in model.body_names:
            continue
        body = model.body_id(name)
        center = centers.get(body, source.body_ipos[link])
        v0, nv = source.mesh_vertadr[mesh], source.mesh_vertnum[mesh]
        f0, nf = source.mesh_faceadr[mesh], source.mesh_facenum[mesh]
        vertices = (source.mesh_vert[v0:v0 + nv] @ rotation(source.geom_quat[geom]).T
                    + source.geom_pos[geom] - center)
        color = tuple(np.rint(255 * source.geom_rgba[geom, :3]).astype(int).tolist())
        if source.geom_matid[geom] >= 0:
            rgba = source.mat_rgba[source.geom_matid[geom]]
            color = tuple(np.rint(255 * rgba[:3]).astype(int).tolist())
        meshes.append((body, vertices.astype(np.float32), source.mesh_face[f0:f0 + nf].copy(), color))
    if not meshes:
        raise ValueError("No visual meshes matched the G1 model")
    return meshes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--check-reset", action="store_true")
    parser.add_argument("--visual-mjcf", type=Path, help="G1 MJCF providing display meshes")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model = Model.load(args.model)
    if (len(model.bodies), len(model.joints)) != (30, 29):
        parser.error("Expected the 30-body G1 drop model")
    cfg = SimulationCfg(
        dt=0.02, sweeps=5, log_startup=True,
        solver=SolverSettings(
            inner=10, affine_bodies=True, joint_dat=True, dat_max_passes=8,
            hybrid_dat_coordinates="unit",
        ),
    )
    visuals = load_visual_meshes(args.visual_mjcf, model) if args.visual_mjcf else ()
    sim = Simulation(model, cfg=cfg, cache_capacity=4096)
    with Viewer(sim, port=args.port, asynchronous=True, visual_meshes=visuals) as view:
        logging.info("Viser: %s", view.url)
        if args.check_reset:
            initial = sim.world.body_pose.numpy()
            initial_velocity = sim.world.body_velocity.numpy()
            for _ in range(2):
                view.set_running(True)
                deadline = time.monotonic() + 30
                while sim.time < 2 - 1e-8:
                    if sim.failed or time.monotonic() > deadline:
                        raise RuntimeError(view.status.content)
                    view.update(publish=False)
                    time.sleep(0.001)
                view.set_running(False)
                while view._pending:
                    view.update(publish=False)
                    time.sleep(0.001)
                assert sim.world.body_pose.numpy()[0, 2] < initial[0, 2] - 0.05
                reset_begin = time.perf_counter()
                view.reset()
                logging.info("Reset completed in %.3f s", time.perf_counter() - reset_begin)
                np.testing.assert_array_equal(sim.world.body_pose.numpy(), initial)
                np.testing.assert_array_equal(sim.world.body_velocity.numpy(), initial_velocity)
                assert sim.time == 0
            logging.info("Reset verified by two live drops")
        serve(view)


if __name__ == "__main__":
    main()
