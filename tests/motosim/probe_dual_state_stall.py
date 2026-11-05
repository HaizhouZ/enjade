"""Offline diagnostics of common translation inside a rigid channel."""

import argparse
import json
from pathlib import Path

import numpy as np

from vertex_lab.solver.runtime import SolverSettings
from vertex_lab.model.body_model import BodyModel
from vertex_lab.model.scene import ContactSettings, Model
from vertex_lab.solver.runtime import Simulation


def scene(gap, radius):
    soft = np.array(
        [[0, -0.01, -0.01], [0, 0.01, -0.01], [0, 0.01, 0.01], [0, -0.01, 0.01]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    walls = np.array(
        [
            [x, y, z]
            for x in (-gap, gap)
            for y, z in ((-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1))
        ],
        dtype=np.float32,
    )
    body = BodyModel(
        walls,
        np.concatenate((faces, faces + 4)),
        mass=1.0,
        inertia=np.eye(3) * 0.01,
        velocity=(1, 0, 0),
    )
    return Model.mesh(
        soft,
        faces,
        mass=0.01,
        contact=ContactSettings(radius=radius, margin=0.02, friction=0, capacity=256),
        bodies=[body],
    )


def run(gap, radius, outers, output, dt=0.01, dat_max_passes=2):
    model = scene(gap, radius)
    rest = model.rest.numpy().astype(np.float64)
    before_gaps = np.array([rest[:4, 0] - rest[4, 0], rest[8, 0] - rest[:4, 0]])
    translated = rest + np.array([dt, 0, 0])
    after_gaps = np.array(
        [translated[:4, 0] - translated[4, 0], translated[8, 0] - translated[:4, 0]]
    )
    assert np.min(before_gaps) > 0
    np.testing.assert_allclose(after_gaps, before_gaps, atol=1e-17, rtol=0)
    sim = Simulation(
        [model],
        dt=dt,
        sweeps=outers,
        gravity=(0, 0, 0),
        solver_options=SolverSettings(
            inner=5, residual_forwarding=True, dat_max_passes=dat_max_passes
        ),
    )
    world = sim.worlds[0]
    velocity = np.zeros((world.n, 3), dtype=np.float32)
    velocity[:, 0] = 1
    world.set_kinematics(world.positions(), velocity)
    owner = sim.solvers[0]
    pcg = sim.solvers[0].pcg
    acceptance = owner.dat
    original_finish = owner.finish_outer
    records = []
    first_states = None
    max_state_change = 0.0

    def finish():
        nonlocal first_states, max_state_change
        residual = pcg.residual.numpy()
        displacement = pcg.displacement.numpy()
        original_finish()
        trial, anchor = owner.trial.numpy()[0], owner.anchor.numpy()[0]
        states = np.stack((trial, anchor))
        if first_states is None:
            first_states = states.copy()
        max_state_change = max(
            max_state_change, float(np.max(np.abs(states - first_states)))
        )
        snapshot = world.contact_snapshot()
        count = int(acceptance.ActiveCount.numpy()[0])
        active = acceptance.Active.numpy()[0, :count]
        coefficients = acceptance.Coefficients.numpy()[0, active]
        factors = acceptance.Next.numpy()[0]
        records.append(
            dict(
                outer=len(records) + 1,
                soft_trial_x=trial[:4, 0].tolist(),
                soft_anchor_x=anchor[:4, 0].tolist(),
                body_trial=owner.bodies.trial.numpy()[0, 0].tolist(),
                body_anchor=owner.bodies.anchor.numpy()[0, 0].tolist(),
                gap_max=float(np.max(np.linalg.norm(trial - anchor, axis=-1))),
                residual_max=float(np.max(np.abs(residual))),
                displacement_max=float(np.max(np.abs(displacement))),
                contacts=len(snapshot["ids"]),
                multiplier_max=float(np.max(np.abs(snapshot["lam"]), initial=0)),
                active_dat_pairs=count,
                active_gap_budget_max=float(np.max(coefficients[:, :4], initial=0)),
                soft_acceptance=factors[:4].tolist(),
                body_acceptance=float(factors[-1]),
            )
        )

    owner.finish_outer = finish
    sim.step()
    result = dict(
        gap=gap,
        radius=radius,
        dt=sim.dt,
        outers=outers,
        dat_max_passes=dat_max_passes,
        feasible_common_translation=dt,
        initial_signed_gaps=before_gaps.tolist(),
        translated_signed_gaps=after_gaps.tolist(),
        max_state_change_from_first_outer=max_state_change,
        records=records,
    )
    if radius == 0 and 0 < gap < 8e-7:
        assert max_state_change == 0, "The constructed stall no longer persists"
        for row in records:
            np.testing.assert_allclose(row["gap_max"], dt, atol=1e-9, rtol=0)
            assert row["active_dat_pairs"] > 0
            assert row["active_gap_budget_max"] == 0
            assert row["multiplier_max"] == 0
            assert row["body_acceptance"] == 0
            assert not any(row["soft_acceptance"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(first=records[0], last=records[-1]), indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gap", type=float, default=4e-7)
    parser.add_argument("--radius", type=float, default=0)
    parser.add_argument("--outers", type=int, default=20)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--dat-max-passes", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(
        args.gap,
        args.radius,
        args.outers,
        args.output,
        dt=args.dt,
        dat_max_passes=args.dat_max_passes,
    )
