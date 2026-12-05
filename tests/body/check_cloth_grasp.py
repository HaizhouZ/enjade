# ruff: noqa: E402
"""Original high-stiffness cloth grasped by two rigid kinematic fingers."""

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "scripts"]
import numpy as np
from grasp_input import load_input, save_run_config, sha256

from enjade.common.runtime import Tensor
from enjade.model.body_model import BodyModel
from enjade.solver.runtime import SolverSettings
from enjade.solver.runtime import Simulation, SimulationCfg


def _host(value):
    """Explicit export for the independent host-side oracle."""
    return value.numpy() if isinstance(value, Tensor) else value


def build(gap_mm=0.85):
    source, motion, identity = load_input()
    group = motion["group"]
    cloth = np.flatnonzero(group == 0)
    np.testing.assert_array_equal(cloth, np.arange(len(cloth)))
    model = source.clone()
    source_data = vars(source.data)
    model_data = vars(model.data)
    model.rest = _host(source.rest)[cloth].copy()
    for key in ("particle_mass", "particle_flags"):
        model_data[key] = source_data[key][cloth].copy()
    for prefix in ("tri", "tet", "edge"):
        topology = _host(source_data[prefix + "_indices"])
        mask = (group[np.maximum(topology, 0)] == 0).all(1)
        for key, value in source_data.items():
            if key.startswith(prefix + "_"):
                model_data[key] = value[mask].copy()
                np.testing.assert_array_equal(
                    _host(model_data[key]), _host(source_data[key])[mask]
                )
    model.validate()
    bodies, groups = [], [np.zeros(len(cloth), np.int32)]
    for side in (1, 2):
        vertices = np.flatnonzero(group == side)
        masses = _host(source.data.particle_mass)[vertices].astype(float)
        points = _host(source.rest)[vertices].astype(float)
        mass = masses.sum()
        center = (points * masses[:, None]).sum(0) / mass
        r = points - center
        inertia = np.eye(3) * np.sum(masses * np.sum(r * r, axis=1))
        inertia -= (r * masses[:, None]).T @ r
        faces = _host(source.data.tri_indices)
        faces = faces[(group[faces] == side).all(1)]
        surface = np.unique(faces)
        remap = np.full(len(group), -1, np.int32)
        remap[surface] = np.arange(len(surface))
        bodies.append(
            BodyModel(
                _host(source.rest)[surface].astype(float) - center,
                remap[faces],
                mass,
                inertia,
                mode="kinematic",
                translation=center,
                name=f"finger-{side}",
            )
        )
        groups.append(np.full(len(surface), side, np.int32))
    model = model.with_bodies(bodies)
    model.contact.stiffness = 1600
    model.name = (
        "rigid-fingers-cloth-v1"
        if gap_mm == 0.30
        else f"rigid-fingers-cloth-gap{gap_mm:g}mm-v1"
    )
    # The old compliant fingers overlap at closure; rigid surfaces need a
    # feasible geometric gap. Preserve the original z trajectory and timing.
    original_targets = motion["targets"].copy()
    displacement = original_targets - original_targets[:1]
    original_gap = (
        bodies[1].world_points()[:, 1].min()
        + displacement[108, 1, 1]
        - bodies[0].world_points()[:, 1].max()
        - displacement[108, 0, 1]
    )
    outward = (gap_mm * model.units_per_meter / 1000 - original_gap) / 2
    progress = np.clip(displacement[:, 0, 1] / displacement[108, 0, 1], 0, 1)
    displacement[:, 0, 1] -= outward * progress
    displacement[:, 1, 1] += outward * progress
    body_targets = np.array([b.translation for b in bodies])[None] + displacement
    motion = dict(
        group=np.concatenate(groups),
        targets=original_targets,
        body_targets=body_targets,
        roots=np.empty(0, np.int32),
        tet=np.empty((0, 4), np.int32),
    )
    identity = copy.deepcopy(identity)
    identity.update(
        profile_id=model.name,
        parent_profile_id=identity["profile_id"],
        input_changes=dict(
            fingers="original surfaces converted to kinematic rigid bodies",
            final_gap_mm=gap_mm,
            original_rigid_gap_mm=float(original_gap * 1000 / model.units_per_meter),
            outward_correction_mm=float(outward * 1000 / model.units_per_meter),
            initial_contact_stiffness_model_units=1600,
            cloth_arrays_unchanged=True,
        ),
        bodies=[b.to_dict() for b in bodies],
        scenario_script_sha256=sha256(__file__),
    )
    return model, motion, identity


def metrics(world, group, patch, frame):
    q, scale = world.positions(), world.model.units_per_meter
    contacts = world.contact_snapshot()
    ids = contacts["ids"]
    groups = np.where(ids >= 0, group[np.maximum(ids, 0)], -1)
    participating = contacts["weights"] != 0
    mask = ((groups == 0) & participating).any(1) & ((groups > 0) & participating).any(
        1
    )
    groups = groups[mask]
    weights, normals = contacts["weights"][mask], contacts["normals"][mask]
    lam = contacts["lam"][mask] / scale
    fn = np.einsum("ij,ij->i", normals, lam)
    cloth_weight = np.sum(weights * (groups == 0), axis=1)
    return dict(
        frame=frame,
        patch_height_mm=float(np.median(q[patch, 2]) * 1000 / scale),
        cloth_max_z_mm=float(q[group == 0, 2].max() * 1000 / scale),
        loaded_contacts=[
            int(np.sum((groups.max(1) == side) & (fn > 1e-8))) for side in (1, 2)
        ],
        normal_force_sum_N=[float(fn[groups.max(1) == side].sum()) for side in (1, 2)],
        cloth_contact_force_N=(cloth_weight[:, None] * lam).sum(0).tolist(),
        body_target_error_mm=float(
            np.abs(
                world.body_pose.numpy()[:, :3] - world.body_target.numpy()[:, :3]
            ).max()
            * 1000
            / scale
        ),
        contacts=len(ids),
    )


def stretch_metrics(model, q):
    tri = _host(model.data.tri_indices)
    edges = np.unique(
        np.sort(
            np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
    q = np.asarray(q)
    rest = np.linalg.norm(
        _host(model.rest)[edges[:, 0]] - _host(model.rest)[edges[:, 1]], axis=1
    )
    stretch = np.linalg.norm(q[:, edges[:, 0]] - q[:, edges[:, 1]], axis=2) / rest
    return dict(
        max_cloth_edge_stretch=float(stretch.max()),
        final_cloth_edge_stretch_max=float(stretch[-1].max()),
        final_cloth_edge_stretch_p99=float(np.quantile(stretch[-1], 0.99)),
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=204)
    ap.add_argument("--gap-mm", type=float, default=0.85)
    args = ap.parse_args()
    if not 1 <= args.frames <= 204 or not np.isfinite(args.gap_mm) or args.gap_mm <= 0:
        ap.error("frames must be 1..204 and gap-mm must be finite and positive")
    args.worlds, args.outer, args.inner = 1, 20, 5
    args.residual_forwarding, args.dt = True, 1 / 120
    args.cache_capacity, args.no_graph, args.audit_frame = 1048576, False, None
    model, motion, identity = build(args.gap_mm)
    args.output.mkdir(parents=True, exist_ok=False)
    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "motion.npz", **motion)
    save_run_config(args.output, model, motion, identity, args)
    print(identity["input_changes"], flush=True)
    sim = Simulation(
        model, cfg=SimulationCfg(dt=args.dt, sweeps=args.outer, solver=SolverSettings(inner=args.inner, residual_forwarding=True)),
    cache_capacity=args.cache_capacity,
        )
    sim.enable_graph()
    world = sim.worlds[0]
    group = motion["group"]
    patch = (
        (group == 0)
        & (abs(_host(model.rest)[:, 0] / model.units_per_meter - 0.22) <= 0.01)
        & (abs(_host(model.rest)[:, 1] / model.units_per_meter + 0.175) <= 0.01)
    )
    assert np.asarray(patch).any()
    q, poses = [world.positions()], [world.body_pose.numpy().copy()]
    rows, status = [], "complete"
    try:
        for frame in range(1, args.frames + 1):
            for body in (0, 1):
                world.set_body_target(
                    body, motion["body_targets"][frame, body], [1, 0, 0, 0]
                )
            sim.step()
            q.append(world.positions())
            poses.append(world.body_pose.numpy().copy())
            rows.append(metrics(world, group, patch, frame))
            if frame % 20 == 0 or frame == args.frames:
                print(json.dumps(rows[-1]), flush=True)
    except Exception as exc:
        status = repr(exc)
        print(status, flush=True)
    np.savez_compressed(
        args.output / "trajectory.npz", q=q, body_pose=poses, dt=args.dt
    )
    hold = [r for r in rows if 156 <= r["frame"] <= 204]
    deformation = stretch_metrics(model, q)
    target_error = max((r["body_target_error_mm"] for r in rows), default=float("inf"))
    height_difference = float(
        np.max(np.abs(np.asarray(poses)[:, 0, 2] - np.asarray(poses)[:, 1, 2]))
        * (1000 / model.units_per_meter)
    )
    # Regression limits for this fixture, not universal material admissibility.
    shape_passed = (
        deformation["max_cloth_edge_stretch"] <= 2.0
        and target_error <= 1.0
        and height_difference <= 1.0
    )
    passed = (
        shape_passed
        and status == "complete"
        and len(rows) == 204
        and len(hold) == 49
        and all(r["patch_height_mm"] >= 50 and all(r["loaded_contacts"]) for r in hold)
        and np.isfinite(q).all()
    )
    report = dict(
        profile_id=model.name,
        status=status,
        frames=len(rows),
        requested_frames=args.frames,
        cloth_vertices=model.soft_vertex_count,
        body_vertices=len(_host(model.rest)) - model.soft_vertex_count,
        outer=args.outer,
        inner=args.inner,
        rf=True,
        dt=args.dt,
        rows=rows,
        passed=bool(passed),
        criterion="All 204 steps; patch >= 50 mm with bilateral load at frames 156..204; max edge stretch <= 2, target lag and finger height difference <= 1 mm.",
        min_hold_patch_height_mm=min(
            (r["patch_height_mm"] for r in hold), default=None
        ),
        bilateral_hold_frames=sum(all(r["loaded_contacts"]) for r in hold),
        run_config_sha256=sha256(args.output / "run-config.json"),
        shape_passed=bool(shape_passed),
        max_body_target_error_mm=target_error,
        max_finger_height_difference_mm=height_difference,
        **deformation,
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
