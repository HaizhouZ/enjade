"""Final-multiplier force/work audit of actual graph-committed grasp states.

All probes restore their scratch. No contact search, AL update, extra solve or
eager replay is used to obtain the measured trajectory.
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
from state_snapshot import snapshot
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.fields import Field
from vertex_lab.runtime import Simulation


def cpu(value):
    return value.detach().cpu().numpy().copy()


class BalanceProbe:
    def __init__(self, sim, model, motion):
        self.sim, self.world = sim, sim.worlds[0]
        self.batch = sim.runtime_batches[0]
        self.local = self.batch.compact_local
        self.rf = self.local.pcg
        self.base = self.rf.base
        self.scale, self.dt = model.units_per_meter, sim.dt
        self.group = motion["group"][self.world.storage_order]
        self.cloth = self.group == 0
        self.mass = model.data["particle_mass"][self.world.storage_order].astype(float)
        assert np.all(
            model.data["particle_flags"][self.world.storage_order][self.cloth] & 1
        )
        self.weight = float(self.mass[self.cloth].sum() * 9.81)
        rest = model.rest[self.world.storage_order].astype(float) / self.scale
        xy = rest[self.cloth, :2]
        cells = np.clip(((xy - xy.min(0)) / np.ptp(xy, axis=0) * 8).astype(int), 0, 7)
        self.cells = cells[:, 0] + 8 * cells[:, 1]

    def field(self, name):
        f = cpu(self.batch.args[1]).reshape(1, -1)[0]
        start = self.local.layout[name]
        return f[start : start + 3 * self.local.n].reshape(-1, 3)

    def bulk(self, position):
        """Two material-only evaluations: with and without material damping."""
        values = self.local.values
        changed = [
            self.batch.args[2],
            values["Q32"],
            values["ContactResponse"],
            values["PlaneActive"],
            values["ContactH"],
            values["ContactPrevious"],
            self.base.inverse,
            self.base.residual,
            self.base.direction,
            self.base.displacement,
            self.base.diagnostic,
            self.rf.history,
            values["Mat0"],
            values["Mat1"],
            values["Mat2"],
        ]
        saved = [v.clone() for v in changed]
        try:
            q = torch.as_tensor(position, device="cuda", dtype=torch.float32)
            self.batch.args[2].view(1, -1, 3)[0].copy_(q)
            values["Q32"][:, 0, :3].copy_(q)
            values["ContactResponse"].zero_()
            values["PlaneActive"].zero_()
            y = self.field(Field.inertia)
            f = cpu(self.batch.args[1]).reshape(1, -1)[0]
            dt32 = f[self.local.layout[Field.dt]]
            invdt2 = np.float32(1) / (dt32 * dt32)
            inertia = (y - position.astype(np.float32)) * (
                self.mass.astype(np.float32) * invdt2
            )[:, None]
            self.local._dispatch_local(0)
            total = cpu(self.base.residual)[:, :, 0].astype(float) - inertia.astype(
                float
            )
            values["Mat0"][:, :, 2].zero_()
            values["Mat1"][:, :, 1].zero_()
            values["Mat2"][:, :, 2].zero_()
            self.local._dispatch_local(0)
            elastic = cpu(self.base.residual)[:, :, 0].astype(float) - inertia.astype(
                float
            )
            return elastic / self.scale, (total - elastic) / self.scale
        finally:
            for destination, old in zip(changed, saved):
                destination.copy_(old)

    def contacts(self, q, old, contacts):
        """Scatter the saved dual lambda once; add the original normal damping."""
        ids = contacts["ids"]
        valid = ids >= 0
        weights = contacts["weights"].astype(float) * valid
        normal = contacts["normals"].astype(float)
        lam = contacts["lam"].astype(float) / self.scale
        safe = np.maximum(ids, 0)
        slip = np.sum((q[safe] - old[safe]) * weights[:, :, None], axis=1)
        ns = np.sum(normal * slip, axis=1)
        ln = np.sum(lam * normal, axis=1)
        damping = (
            normal
            * np.where(
                (ln > 0) & (ns < 0), -contacts["params"][:, 2] / self.dt * ns, 0
            )[:, None]
        )
        normal_force = ln[:, None] * normal
        friction = lam - normal_force
        plane = contacts["keys"][:, 0] == 2
        result = {}
        for body, selected in (("self", ~plane), ("plane", plane)):
            for component, force in (
                ("normal", normal_force),
                ("friction", friction),
                ("damping", damping),
            ):
                field = np.zeros_like(q)
                for corner in range(4):
                    live = selected & valid[:, corner]
                    np.add.at(
                        field,
                        ids[live, corner],
                        weights[live, corner, None] * force[live],
                    )
                result[body + "_" + component] = field
        return result

    def evaluate(self, position, old_q, old_v, contacts, committed_velocity=None):
        q = position.astype(float) / self.scale
        old, vold = old_q.astype(float) / self.scale, old_v.astype(float) / self.scale
        velocity = (
            (q - old) / self.dt
            if committed_velocity is None
            else committed_velocity.astype(float) / self.scale
        )
        acceleration = (velocity - vold) / self.dt
        dq, dv = q - old, velocity - vold
        elastic, damping = self.bulk(position)
        forces = self.contacts(q, old, contacts)
        forces.update(
            elastic=elastic,
            material_damping=damping,
            gravity=np.column_stack((np.zeros((len(q), 2)), -9.81 * self.mass)),
            external=cpu(self.world.force).reshape(-1, 3).astype(float) / self.scale,
        )
        inertia = self.mass[:, None] * acceleration
        physical = sum(forces.values())
        numerical = inertia - physical
        mask = self.cloth
        cmass = self.mass[mask]
        nz = numerical[mask, 2]
        ratio = nz / (cmass * 9.81)
        contact_vertex = np.zeros(len(q), dtype=bool)
        live = np.linalg.norm(contacts["lam"], axis=1) / self.scale > 1e-8
        contact_vertex[contacts["ids"][live][contacts["ids"][live] >= 0]] = True
        cell_mass = np.bincount(self.cells, weights=cmass, minlength=64)
        cell_force = np.bincount(self.cells, weights=nz, minlength=64)
        cell_ratio = cell_force / (cell_mass * 9.81)
        cell_contacts = np.bincount(
            self.cells, weights=contact_vertex[mask], minlength=64
        )
        free = cell_contacts == 0
        rising_force_descending = (nz > 0) & (dq[mask, 2] < 0)
        spatial = dict(
            upward_mass_fraction=float(cmass[nz > 0].sum() / cmass.sum()),
            above_half_weight_mass_fraction=float(
                cmass[ratio > 0.5].sum() / cmass.sum()
            ),
            patch_ratios=cell_ratio.tolist(),
            patch_above_half_weight_mass_fraction=float(
                cell_mass[cell_ratio > 0.5].sum() / cmass.sum()
            ),
            no_contact_patch_count=int(free.sum()),
            no_contact_patch_above_half_weight_mass_fraction=float(
                cell_mass[free & (cell_ratio > 0.5)].sum()
                / max(cell_mass[free].sum(), 1e-30)
            ),
            upward_num_work_on_descending_J=float(
                np.sum(
                    nz[rising_force_descending] * dq[mask, 2][rising_force_descending]
                )
            ),
            gravity_work_same_descending_J=float(
                np.sum(
                    -cmass[rising_force_descending]
                    * 9.81
                    * dq[mask, 2][rising_force_descending]
                )
            ),
        )

        def work(force):
            return float(np.sum(force[mask] * dq[mask]))

        def net(force):
            return force[mask].sum(axis=0).tolist()

        dg = -work(forces["gravity"])
        dk = float(
            0.5
            * np.sum(self.mass[mask, None] * (velocity[mask] ** 2 - vold[mask] ** 2))
        )
        be = float(0.5 * np.sum(self.mass[mask, None] * dv[mask] ** 2))
        numeric_work = work(numerical)
        physical_work = {name: work(value) for name, value in forces.items()}
        balance = (
            dk
            + dg
            + be
            - sum(v for k, v in physical_work.items() if k != "gravity")
            - numeric_work
        )
        result = dict(
            spatial=spatial,
            forces_N={name: net(value) for name, value in forces.items()},
            inertia_N=net(inertia),
            numerical_force_N=net(numerical),
            numerical_vertical_over_weight=float(
                numerical[mask, 2].sum() / self.weight
            ),
            numerical_vertical_l1_over_weight=float(
                np.abs(numerical[mask, 2]).sum() / self.weight
            ),
            work_J=physical_work,
            numerical_work_J=numeric_work,
            numerical_vertical_work_J=float(np.sum(numerical[mask, 2] * dq[mask, 2])),
            delta_gravity_energy_J=dg,
            delta_kinetic_energy_J=dk,
            backward_euler_term_J=be,
            work_identity_error_J=balance,
            com_acceleration_m_s2=(
                inertia[mask].sum(0) / self.mass[mask].sum()
            ).tolist(),
            bulk_net_over_weight=float(
                np.linalg.norm((elastic + damping)[mask].sum(0)) / self.weight
            ),
            position_velocity_error_m=float(
                np.abs(dq[mask] - self.dt * velocity[mask]).max()
            ),
        )
        return result, numerical


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inner", type=int)
    args = parser.parse_args()
    model, motion, identity = load_input()
    run = argparse.Namespace(
        **identity["profile"]["run_defaults"], no_graph=False, audit_frame=None
    )
    if args.inner is not None:
        run.inner = args.inner
    args.output.mkdir(parents=True, exist_ok=False)
    model.save(args.output / "model.npz")
    np.savez_compressed(args.output / "motion.npz", **motion)
    config = save_run_config(args.output, model, motion, identity, run)
    print(
        json.dumps(dict(profile=identity["profile_id"], solver=config["solver"])),
        flush=True,
    )
    sim = Simulation(
        [model], dt=run.dt, sweeps=run.outer, cache_capacity=run.cache_capacity
    )
    install_dual_state_local_pcg(sim, run.inner, residual_forwarding=True)
    sim.enable_graph()
    probe = BalanceProbe(sim, model, motion)
    b, w = sim.runtime_batches[0], sim.worlds[0]
    rows = []
    for frame in range(1, run.frames + 1):
        target = model.rest.copy()
        for side in (1, 2):
            target[motion["group"] == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        w.set_targets(target)
        oldq, oldv = cpu(b.args[2]).reshape(-1, 3), cpu(b.velocity).reshape(-1, 3)
        sim.step()
        checkpoint = snapshot(sim) if frame in (1, 132, 204) else None
        q = cpu(b.args[2]).reshape(-1, 3)
        trial = cpu(b.nonlocal_step.trial)[0]
        contacts = w.contact_snapshot()
        anchor_result, fn = probe.evaluate(
            q, oldq, oldv, contacts, cpu(b.velocity).reshape(-1, 3)
        )
        trial_result, _ = probe.evaluate(trial, oldq, oldv, contacts)
        if checkpoint is not None:
            changed = []
            for dst, saved in checkpoint:
                if not torch.equal(
                    dst.contiguous().reshape(-1).view(torch.uint8),
                    saved.contiguous().reshape(-1).view(torch.uint8),
                ):
                    names = [
                        key
                        for key, value in probe.local.values.items()
                        if value.data_ptr() == dst.data_ptr()
                    ]
                    names += [
                        key
                        for key, value in b.storage.items()
                        if isinstance(value, torch.Tensor)
                        and value.data_ptr() == dst.data_ptr()
                    ]
                    changed.append(
                        dict(
                            names=names,
                            shape=list(dst.shape),
                            dtype=str(dst.dtype),
                            max_difference=float(
                                (dst.float() - saved.float()).abs().max()
                            ),
                        )
                    )
            assert not changed, f"Probe changed simulation state: {changed}"
            print("RESTORED", frame, flush=True)
            del checkpoint
        row = dict(
            frame=frame,
            anchor=anchor_result,
            trial=trial_result,
            minmax_contact_lambda_N=[
                float(contacts["lam"].min(initial=0) / model.units_per_meter),
                float(contacts["lam"].max(initial=0) / model.units_per_meter),
            ],
            anchor_trial_max_mm=float(
                np.linalg.norm(q - trial, axis=1).max() * 1000 / model.units_per_meter
            ),
        )
        rows.append(row)
        with (args.output / "rows.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if frame in (64, 108, 132, 156, 180, 204):
            np.savez_compressed(
                args.output / f"fields-{frame:04d}.npz",
                q=q,
                group=probe.group,
                numerical_force_N=fn,
                mass=probe.mass,
            )
        if frame % 20 == 0 or frame == run.frames:
            print(
                json.dumps(
                    dict(
                        frame=frame,
                        numerical_z_over_weight=anchor_result[
                            "numerical_vertical_over_weight"
                        ],
                        numerical_work_J=anchor_result["numerical_work_J"],
                        bulk_net_over_weight=anchor_result["bulk_net_over_weight"],
                        identity_error_J=anchor_result["work_identity_error_J"],
                    )
                ),
                flush=True,
            )
    summary = {}
    for name, lo, hi in (
        ("all", 1, 204),
        ("closing", 64, 108),
        ("lifting", 109, 155),
        ("hold", 156, 204),
    ):
        selected = [r for r in rows if lo <= r["frame"] <= hi]
        s = {}
        for state in ("anchor", "trial"):
            state_rows = [r[state] for r in selected]
            ratio = np.array([r["numerical_vertical_over_weight"] for r in state_rows])
            s[state] = dict(
                numerical_upward_frames=int((ratio > 0).sum()),
                frames=len(ratio),
                numerical_z_over_weight_mean=float(ratio.mean()),
                numerical_z_over_weight_quantiles=np.quantile(
                    ratio, [0, 0.1, 0.5, 0.9, 1]
                ).tolist(),
                numerical_impulse_z_Ns=float(ratio.sum() * probe.weight * run.dt),
                numerical_work_J=sum(r["numerical_work_J"] for r in state_rows),
                numerical_vertical_work_J=sum(
                    r["numerical_vertical_work_J"] for r in state_rows
                ),
                delta_gravity_energy_J=sum(
                    r["delta_gravity_energy_J"] for r in state_rows
                ),
                delta_kinetic_energy_J=sum(
                    r["delta_kinetic_energy_J"] for r in state_rows
                ),
                backward_euler_term_J=sum(
                    r["backward_euler_term_J"] for r in state_rows
                ),
                force_z_mean_N={
                    key: float(np.mean([r["forces_N"][key][2] for r in state_rows]))
                    for key in state_rows[0]["forces_N"]
                },
                work_J={
                    key: sum(r["work_J"][key] for r in state_rows)
                    for key in state_rows[0]["work_J"]
                },
                mean_upward_mass_fraction=float(
                    np.mean([r["spatial"]["upward_mass_fraction"] for r in state_rows])
                ),
                mean_above_half_weight_mass_fraction=float(
                    np.mean(
                        [
                            r["spatial"]["above_half_weight_mass_fraction"]
                            for r in state_rows
                        ]
                    )
                ),
                mean_patch_above_half_weight_mass_fraction=float(
                    np.mean(
                        [
                            r["spatial"]["patch_above_half_weight_mass_fraction"]
                            for r in state_rows
                        ]
                    )
                ),
                mean_no_contact_patch_above_half_weight_mass_fraction=float(
                    np.mean(
                        [
                            r["spatial"][
                                "no_contact_patch_above_half_weight_mass_fraction"
                            ]
                            for r in state_rows
                        ]
                    )
                ),
                upward_num_work_on_descending_J=sum(
                    r["spatial"]["upward_num_work_on_descending_J"] for r in state_rows
                ),
                gravity_work_same_descending_J=sum(
                    r["spatial"]["gravity_work_same_descending_J"] for r in state_rows
                ),
            )
        summary[name] = s
    report = dict(
        profile_id=identity["profile_id"],
        physics_sha256=config["effective"]["model_physics_sha256"],
        solver=config["solver"],
        cloth_weight_N=probe.weight,
        summary=summary,
        maximum_work_identity_error_J=max(
            abs(r["anchor"]["work_identity_error_J"]) for r in rows
        ),
        maximum_bulk_net_over_weight=max(
            r["anchor"]["bulk_net_over_weight"] for r in rows
        ),
        restored_state_checks=[1, 132, 204],
        force_definition="Final stored dual lambda, last actual contact geometry, original damping; no extra AL penalty or geometry refresh",
        work_definition="End-force discrete work, includes backward-Euler term; elastic work is not exact elastic potential change",
        rows=rows,
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DONE", json.dumps(summary["hold"]), flush=True)


if __name__ == "__main__":
    main()
