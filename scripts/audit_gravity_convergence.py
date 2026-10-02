"""Read-only convergence probes on the versioned grasp's actual frozen systems.

Extra matrix actions and longer reference solves occur only in discarded eager
replays. The main trajectory always resumes from the untouched graph result.
"""
# ruff: noqa: E402

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests/grasp")]
from grasp_input import load_input, save_run_config
from simulate_grasp import metrics, volumes
from state_snapshot import snapshot, restore
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.fields import Field
from vertex_lab.runtime import Simulation


def cpu(x):
    return x.detach().cpu().numpy().astype(np.float64)


class Observer:
    def __init__(self, sim, model, motion, frame, output, reference_iterations):
        self.sim, self.model, self.frame, self.output = sim, model, frame, output
        self.batch = sim.runtime_batches[0]
        self.owner = self.batch.nonlocal_step
        self.rf = self.batch.compact_local.pcg
        self.base = self.rf.base
        order = sim.worlds[0].storage_order
        self.group = motion["group"][order]
        self.mass = model.data["particle_mass"][order].astype(np.float64)
        self.scale = model.units_per_meter
        self.cloth = self.group == 0
        self.weight = float(self.mass[self.cloth].sum() * 9.81)
        self.outer, self.iteration = 0, 0
        self.rows, self.frozen, self.fields = [], [], {}
        self.saved_methods = (
            self.rf.initialize,
            self.rf.update,
            self.rf.vectors["seed_update"],
            self.rf.vectors["direction_finish"],
        )
        self.reference_iterations = reference_iterations

    def measure(self, vector):
        f = (
            cpu(vector)[:, :, 0] / self.scale
            if isinstance(vector, torch.Tensor)
            else vector / self.scale
        )
        f = f[self.cloth]
        gravity = -9.81 * self.mass[self.cloth]
        return dict(
            cloth_vertical_l2_N=float(np.linalg.norm(f[:, 2])),
            cloth_horizontal_l2_N=float(np.linalg.norm(f[:, :2])),
            cloth_total_l2_N=float(np.linalg.norm(f)),
            cloth_net_vertical_N=float(f[:, 2].sum()),
            cloth_net_vertical_over_weight=float(f[:, 2].sum() / self.weight),
            cloth_vertical_l1_over_weight=float(np.abs(f[:, 2]).sum() / self.weight),
            cloth_gravity_load_projection=float(
                f[:, 2] @ gravity / (gravity @ gravity)
            ),
        )

    def record(self, stage, r=None):
        r = self.base.residual if r is None else r
        row = dict(frame=self.frame, outer=self.outer, stage=stage, **self.measure(r))
        self.rows.append(row)
        if self.outer == self.sim.sweeps:
            self.fields[stage] = (
                cpu(r)[:, :, 0] if isinstance(r, torch.Tensor) else r.copy()
            )
        return row

    def apply(self, value):
        # The caller saves/restores solver scratch around all diagnostic actions.
        self.base.direction[:, :, 0].copy_(
            torch.as_tensor(value, device="cuda", dtype=torch.float32)
        )
        self.base.local._dispatch_local(0, "_action")
        return cpu(self.base.action)[:, :, 0]

    def probe_final(self):
        scratch = [
            self.base.direction,
            self.base.action,
            self.base.products,
            self.base.scalars,
        ]
        saved = [x.clone() for x in scratch]
        try:
            x = cpu(self.base.displacement)[:, :, 0]
            r = self.rhs - self.apply(x)
            row = self.record("true_linear_final", r)
            recurrence = cpu(self.base.residual)[:, :, 0]
            row["recurrence_error_l2_N"] = float(
                np.linalg.norm(r - recurrence) / self.scale
            )
            row["relative_true_residual_all_dofs"] = float(
                np.linalg.norm(r) / max(np.linalg.norm(self.rhs), 1e-30)
            )
            if self.outer == self.sim.sweeps:
                self.reference()
        finally:
            for dst, value in zip(scratch, saved):
                dst.copy_(value)

    def reference(self):
        """No RF, same b/A/block inverse; FP64 recurrence with FP32 GPU A."""
        packed = cpu(self.base.inverse)[:, :, 0]
        inverse = packed[:, np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])]
        r = self.rhs.copy()
        x = np.zeros_like(r)
        z = np.einsum("nij,nj->ni", inverse, r)
        p = z.copy()
        rho = float(np.sum(r * z))
        for iteration in range(1, self.reference_iterations + 1):
            ap = self.apply(p)
            curvature = float(np.sum(p * ap))
            if rho <= 0 or curvature <= 0 or not np.isfinite(curvature):
                self.frozen.append(
                    dict(
                        iteration=iteration, stopped=True, rho=rho, curvature=curvature
                    )
                )
                break
            alpha = rho / curvature
            x += alpha * p
            r -= alpha * ap
            if iteration in (5, 20, 100, self.reference_iterations):
                true = self.rhs - self.apply(x)
                self.frozen.append(dict(iteration=iteration, **self.measure(true)))
                self.fields[f"no_rf_{iteration}"] = true.copy()
            z = np.einsum("nij,nj->ni", inverse, r)
            newrho = float(np.sum(r * z))
            p = z + (newrho / rho) * p
            rho = newrho

    def install(self):
        init, update, seed, finish = self.saved_methods

        def initialize(*args):
            init(*args)
            self.outer += 1
            self.iteration = 0
            self.rhs = cpu(self.base.residual)[:, :, 0]
            self.record("assembled")

        def seeded(*args):
            seed(*args)
            self.record("rf_seed")

        def updated(*args):
            update(*args)
            self.iteration += 1
            self.record(f"pcg_{self.iteration}")

        def finished(*args):
            finish(*args)
            self.probe_final()

        self.rf.initialize, self.rf.update = initialize, updated
        self.rf.vectors["seed_update"] = seeded
        self.rf.vectors["direction_finish"] = finished

    def uninstall(self):
        (
            self.rf.initialize,
            self.rf.update,
            self.rf.vectors["seed_update"],
            self.rf.vectors["direction_finish"],
        ) = self.saved_methods

    def endpoints(self):
        # This replay is disposable. These are NEXT augmented-system RHS values
        # after the final AL update, not physical residuals using final lambda.
        # For committed force/work balance, use audit_anchor_balance.py instead.
        p, b, local = self.owner, self.batch, self.base.local
        result = {}
        p.state("trial_bind")
        # DAT clears public search counts; the live rows belong to stable slots.
        b.args[0].view(b.size, -1)[:, Field.contact_count].copy_(
            b.contact_slots.tensors["control"][:, 1]
        )
        self.base.initialize_rf(*b.args, 0)
        result["next_augmented_trial_last_contact_geometry"] = self.measure(
            self.base.residual
        )
        p.state("anchor_bind")
        p.refresh(first=False)
        self.base.initialize_rf(*b.args, 0)
        result["next_augmented_trial_refreshed_contact_geometry"] = self.measure(
            self.base.residual
        )
        p.state("anchor_bind")
        if "contact_prepare" in p.stages:
            p.stages["contact_prepare"](*b.args)
        self.base.initialize_rf(*b.args, 0)
        result["next_augmented_anchor_refreshed_contact_geometry"] = self.measure(
            self.base.residual
        )
        self.fields["next_augmented_anchor"] = cpu(self.base.residual)[:, :, 0]
        f = b.args[1].view(1, -1)
        start = local.layout[Field.inertia]
        inertia = cpu(f[:, start : start + 3 * local.n].view(1, local.n, 3))[0]
        trial, anchor = cpu(p.trial)[0], cpu(p.anchor)[0]
        mass, mask = self.mass, self.cloth
        total = mass[mask].sum()
        delta = (anchor - trial) / self.scale
        result["anchor_minus_trial_cloth_com_z_mm"] = float(
            np.sum(delta[mask, 2] * mass[mask]) / total * 1000
        )
        result["anchor_minus_trial_cloth_max_mm"] = float(
            np.linalg.norm(delta[mask], axis=1).max() * 1000
        )
        for name, q in (("trial", trial), ("anchor", anchor)):
            # a = (q-y)/dt² + g; y already includes gravity and external force.
            a = (q - inertia) / self.scale / self.sim.dt**2
            a[:, 2] -= 9.81
            mean = np.sum(a[mask] * mass[mask, None], axis=0) / total
            result[name + "_cloth_com_acceleration_m_s2"] = mean.tolist()
        self.fields.update(q=anchor, group=self.group, mass=self.mass)
        np.savez_compressed(
            self.output / f"frame-{self.frame:04d}-fields.npz", **self.fields
        )
        return result


def main(observer_type=Observer, reference_iterations_default=20, caveats=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--probe-frames", type=int, nargs="+", default=[1, 64, 108, 132, 156, 180, 204]
    )
    parser.add_argument(
        "--reference-iterations", type=int, default=reference_iterations_default
    )
    args = parser.parse_args()
    model, motion, identity = load_input()
    run = argparse.Namespace(
        **identity["profile"]["run_defaults"], no_graph=False, audit_frame=None
    )
    args.output.mkdir(parents=True, exist_ok=False)
    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "motion.npz", **motion)
    config = save_run_config(args.output, model, motion, identity, run)
    print(
        json.dumps(
            dict(
                input=identity["profile_id"],
                solver=config["solver"],
                probe_frames=args.probe_frames,
            )
        ),
        flush=True,
    )
    sim = Simulation(
        [model], dt=run.dt, sweeps=run.outer, cache_capacity=run.cache_capacity
    )
    install_dual_state_local_pcg(sim, run.inner, residual_forwarding=True)
    sim.enable_graph()
    world = sim.worlds[0]
    rows, audits = [], []
    rest_volume = volumes(model.rest, motion["tet"])
    for frame in range(1, run.frames + 1):
        target = model.rest.copy()
        for side in (1, 2):
            target[motion["group"] == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        world.set_targets(target)
        selected = frame in args.probe_frames
        before = snapshot(sim) if selected else None
        entry_time = sim.time
        sim.step()
        if selected:
            after, graph, exit_time = snapshot(sim), sim.graph, sim.time
            expected = world.positions()
            restore(sim, before)
            sim.time, sim.graph = entry_time, None
            observer = observer_type(
                sim, model, motion, frame, args.output, args.reference_iterations
            )
            observer.install()
            try:
                sim.step()
            finally:
                observer.uninstall()
            error = float(
                np.abs(world.positions() - expected).max() / model.units_per_meter
            )
            result = dict(
                frame=frame,
                cloth_weight_N=observer.weight,
                replay_max_position_difference_m=error,
                rows=observer.rows,
                frozen_no_rf=observer.frozen,
                endpoints=observer.endpoints(),
            )
            (args.output / f"frame-{frame:04d}.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            audits.append(result)
            restore(sim, after)
            sim.time, sim.graph = exit_time, graph
            del before, after
            print(
                json.dumps(
                    dict(
                        frame=frame,
                        replay_max_position_difference_m=error,
                        final_linear=observer.rows[-1],
                        endpoints=result["endpoints"],
                    )
                ),
                flush=True,
            )
        if frame % 20 == 0 or selected:
            row = metrics(world, motion, rest_volume, frame)
            rows.append(row)
            print(
                json.dumps(
                    dict(graph_frame=frame, cloth_mean_z_mm=row["cloth_mean_z_mm"])
                ),
                flush=True,
            )
    report = dict(
        profile_id=identity["profile_id"],
        model_physics_sha256=config["effective"]["model_physics_sha256"],
        completed_frames=run.frames,
        audits=audits,
        graph_rows=rows,
        reference_iterations=args.reference_iterations,
        caveats=caveats
        or [
            "Diagnostic only; no GPU performance timing",
            "Fixed-budget frozen solve is not ground truth",
            "Endpoint force probes refresh contact geometry, freeze AL state and are discarded",
            "Residual is dynamic force imbalance including inertia, not gravity alone",
        ],
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DONE", args.output, flush=True)


if __name__ == "__main__":
    main()
