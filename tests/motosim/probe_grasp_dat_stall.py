"""Observe actual DAT acceptances; all CPU work is offline diagnostics, not timing."""

# ruff: noqa: E402
import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/performance", "tests/body", "tests/motosim"]
import numpy as np
from production_cost import source_identity
from profile_scenes import load_case

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.common import runtime as gpu
from vertex_lab.solver.runtime import Simulation


def rigid_scene():
    from check_rotation_contact import cuboid

    from vertex_lab.model.scene import Model

    bodies = [
        cuboid([0.02, 0.02, 0.02], [0, y, 0.021], "dynamic") for y in (-0.03, 0.03)
    ]
    bodies += [
        cuboid([0.01, 0.07, 0.025], [x, 0, 0.026], "kinematic") for x in (-0.06, 0.06)
    ]
    model = Model.mesh([], bodies=bodies, planes=[(0, 0, 1, 0)])
    model.contact.capacity = 4096
    model.contact.stiffness = 1600
    model.contact.beta = 1000
    model.contact.friction = 1.0
    return model, dict(dt=1 / 120, outer=10, inner=5, frames=180), None


class Observer:
    def __init__(self, sim):
        self.owner = sim.solvers[0]
        self.accept = self.owner.dat
        self.n = sim.worlds[0].n
        self.extent = self.accept.Next.shape[1]
        self.steps = sim.sweeps + 1
        sources = dict(
            before=self.owner.anchor,
            trial=self.owner.trial,
            after=self.owner.anchor,
            factors=self.accept.Next,
            caps=self.accept.Caps,
        )
        self.buffers = {
            k: gpu.empty((self.steps, *v.shape), dtype=v.dtype)
            for k, v in sources.items()
        }
        self.original = self.owner.advance_anchor
        self.cursor = 0
        self.owner.advance_anchor = self.advance
        body = sim.worlds[0].model.data.vertex_body
        body = body.numpy() if isinstance(body, gpu.Tensor) else np.asarray(body)
        self.mapping = np.where(body >= 0, self.n + body, np.arange(self.n))
        self.valid = np.unique(self.mapping)
        self.body = body
        self.streak = np.zeros(self.extent, int)
        self.max_streak = np.zeros(self.extent, int)
        self.events = []
        self.samples = []
        self.near_events = []
        self.final = []
        self.positions = []
        self.best = []

    def advance(self, first=False, bound=False):
        if first:
            self.cursor = 0
        i = self.cursor
        self.buffers["before"][i].copy_(self.owner.anchor)
        self.buffers["trial"][i].copy_(self.owner.trial)
        self.original(first=first, bound=bound)
        self.buffers["after"][i].copy_(self.owner.anchor)
        self.buffers["factors"][i].copy_(self.accept.Next)
        self.buffers["caps"][i].copy_(self.accept.Caps)
        self.cursor += 1

    def snapshot(self, path, frame):
        data = dict(
            F=self.accept.F.numpy(),
            Coefficients=self.accept.Coefficients.numpy(),
            Active=self.accept.Active.numpy(),
            ActiveCount=self.accept.ActiveCount.numpy(),
            Caps=self.accept.Caps.numpy(),
            Count=self.accept.Count.numpy(),
            Header=self.accept.I.numpy(),
        )
        np.savez_compressed(
            path,
            **data,
            vertices=self.n,
            bodies=self.extent - self.n,
            frame=frame,
            old=self.accept.Next.numpy(),
            before=self.host["before"][-1],
            trial=self.host["trial"][-1],
            after=self.host["after"][-1],
        )

    def read(self, frame, output):
        self.host = {k: v.numpy()[:, 0] for k, v in self.buffers.items()}
        before, trial, after = (self.host[k] for k in ("before", "trial", "after"))
        proposed = np.linalg.norm(trial.astype(float) - before, axis=-1)
        movement = np.linalg.norm(after.astype(float) - before, axis=-1)
        remainder = np.linalg.norm(trial.astype(float) - after, axis=-1)
        self.positions.append(after[-1].copy())
        reduced = []
        for array in (proposed, movement, remainder):
            mapped = np.zeros((self.steps, self.extent))
            for i in range(self.steps):
                np.maximum.at(mapped[i], self.mapping, array[i])
            reduced.append(mapped)
        proposed, movement, remainder = reduced
        factors = self.host["factors"]
        requested = proposed > 1e-6
        zero = requested & (factors == 0)
        near = requested & (factors <= 1e-3)
        for i in range(self.steps):
            for v in np.flatnonzero(near[i]):
                self.near_events.append(
                    dict(
                        frame=frame,
                        acceptance=i,
                        owner=int(v),
                        factor=float(factors[i, v]),
                        proposed_m=float(proposed[i, v]),
                        movement_m=float(movement[i, v]),
                        factors_same_frame=factors[:, v].tolist(),
                        remainder_same_frame_m=remainder[:, v].tolist(),
                    )
                )
            self.streak = np.where(zero[i], self.streak + 1, 0)
            self.max_streak = np.maximum(self.max_streak, self.streak)
            if np.max(self.streak) >= 5:
                ids = np.flatnonzero(self.streak >= 5)
                self.events.append(
                    dict(
                        frame=frame,
                        acceptance=i,
                        owners=ids.tolist(),
                        streak=self.streak[ids].tolist(),
                        proposed_m=proposed[i, ids].tolist(),
                        movement_m=movement[i, ids].tolist(),
                    )
                )
        self.samples.append(
            dict(
                frame=frame,
                requested_owner_acceptances=int(requested.sum()),
                exact_zero_owner_acceptances=int(zero.sum()),
                near_zero_owner_acceptances=int(near.sum()),
                min_requested_factor=float(np.min(factors[requested], initial=1)),
                frozen_owner_acceptances=int(np.sum(requested & (movement <= 1e-8))),
                max_proposed_m=float(proposed.max()),
                max_remaining_m=float(remainder.max()),
                final_max_remaining_m=float(remainder[-1].max()),
                final_zero_owners=np.flatnonzero(zero[-1]).tolist(),
                max_zero_streak=int(self.max_streak.max()),
                body_final_factors=factors[-1, self.n :].tolist(),
                body_final_remainder_m=remainder[-1, self.n :].tolist(),
            )
        )
        self.final.append(
            np.stack((proposed[-1], movement[-1], remainder[-1], factors[-1]))
        )
        # Keep time-separated strongest final-outer restrictions for independent LP checks.
        score = float(
            np.max(np.where(requested[-1], remainder[-1] * (1 - factors[-1]), 0))
        )
        bucket = (frame - 1) // 60
        if bucket >= len(self.best):
            self.best.append(-1.0)
        if score > self.best[bucket]:
            self.best[bucket] = score
            self.snapshot(output / f"snapshot-{bucket:02d}.npz", frame)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--case", choices=["franka", "rigid"], required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--outer", type=int)
    ap.add_argument("--inner", type=int)
    ap.add_argument("--dat-max-passes", type=int, default=2)
    ap.add_argument(
        "--translate-x",
        type=float,
        default=0.0,
        help="Rigid grasp only: translate along opposing contact normals after frame 180",
    )
    ap.add_argument(
        "--input",
        type=Path,
        default=Path("build/production-acceptance/franka-combined"),
    )
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    model, meta, controller = (
        load_case("franka_2fold", a.input) if a.case == "franka" else rigid_scene()
    )
    for name in ("outer", "inner"):
        value = getattr(a, name)
        if value is not None:
            if value < 1:
                ap.error(f"--{name} must be positive")
            meta[name] = value
    if a.translate_x:
        if a.case != "rigid":
            ap.error("--translate-x is for the rigid grasp fixture")
        meta.update(
            frames=360,
            translation_x_m=a.translate_x,
            translation_start_frame=180,
            translation_frames=120,
        )
    frames = a.frames or meta["frames"]
    sim = Simulation(
        [model],
        dt=meta["dt"],
        sweeps=meta["outer"],
        cache_capacity=32768 if a.case == "rigid" else 0,
        solver_options=SolverSettings(
            inner=meta["inner"],
            residual_forwarding=True,
            linesearch=a.case == "franka",
            dat_max_passes=a.dat_max_passes,
        ),
    )
    observer = Observer(sim)
    if a.case == "franka":
        run = sim.capture_run(controller=controller, record=frames)
    else:
        sim.enable_graph()
    failure = None
    try:
        for frame in range(1, frames + 1):
            if a.case == "franka":
                run.launch(1)
                status = run.result()
                if status["error"]:
                    raise RuntimeError(str(status))
            else:
                f = frame - 1
                close = min(1.0, f / 40)
                lift = min(1.0, max(0.0, (f - 60) / 80)) * 0.1
                horizontal = a.translate_x * min(1.0, max(0.0, (f - 180) / 120))
                for b, sign in [(2, -1), (3, 1)]:
                    sim.worlds[0].set_body_target(
                        b,
                        [
                            horizontal + sign * (0.06 + (0.0319 - 0.06) * close),
                            0,
                            0.026 + lift,
                        ],
                        [1, 0, 0, 0],
                    )
                sim.step()
            observer.read(frame, a.output)
            if frame % 60 == 0:
                print(a.case, observer.samples[-1], flush=True)
    except Exception as exc:
        failure = repr(exc)
    report = dict(
        case=a.case,
        identity=source_identity(),
        metadata=meta,
        frames_completed=len(observer.samples),
        failure=failure,
        thresholds=dict(request_m=1e-6, near_zero_factor=1e-3),
        exact_zero_max_consecutive_acceptances=int(observer.max_streak.max()),
        max_streak_owners={
            str(i): int(observer.max_streak[i])
            for i in observer.valid
            if observer.max_streak[i]
        },
        samples=observer.samples,
        events=observer.events,
        near_events=observer.near_events,
        scope=f"Relative DAT, max {a.dat_max_passes} passes; diagnostic copies only, no timing claims",
        linesearch=a.case == "franka",
    )
    np.savez_compressed(
        a.output / "observations.npz",
        final=np.array(observer.final),
        positions=np.array(observer.positions),
        vertex_body=observer.body,
    )
    if a.case == "franka":
        records = run.records[0]
        np.savez_compressed(
            a.output / "trajectory.npz",
            **{k: v.numpy() for k, v in records.items()},
            dt=meta["dt"],
        )
        (a.output / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
        model_path = a.output / "model.npz"
        if not model_path.exists():
            model_path.symlink_to((a.input / "model.npz").resolve())
        report["status"] = run.result()
        report["lift_samples"] = {
            str(f): dict(
                body_loads=records["body_loads"][f].numpy().tolist(),
                cloth_top_m=float(
                    observer.positions[f - 1][: model.soft_vertex_count, 2].max()
                ),
            )
            for f in [300, 600, 900, 1000, 1260]
            if f <= len(observer.samples)
        }
    else:
        report["final_body_poses"] = sim.worlds[0].body_pose.numpy().tolist()
    (a.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in [
                    "samples",
                    "events",
                    "metadata",
                    "identity",
                    "max_streak_owners",
                ]
            },
            indent=2,
        ),
        flush=True,
    )
    if failure:
        raise SystemExit(failure)


if __name__ == "__main__":
    main()
