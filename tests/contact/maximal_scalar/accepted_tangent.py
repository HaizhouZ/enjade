"""Experimental mesh history recovery for the flat W1 ABD sandwich."""

from pathlib import Path


import cutlass
from cutlass import cute
from cutlass.cute.runtime import load_module
import cuda.bindings.driver as cuda

from vertex_lab.common.math import dot, sym_index
from vertex_lab.common.views import local_arrays
from vertex_lab.model.body import _surface_point
from vertex_lab.model.data import SurfacePhase, TransitionPhase
from vertex_lab.solver.dual_state_local_pcg import update_point
from vertex_lab.contact.response import project_recovered_force
from vertex_lab.contact.contact_area import EPISODE_DECAY


@cute.kernel
def _recover(
    policy: cutlass.Int32,
    counter: cute.Tensor,
    header: cute.Tensor,
    trial: cute.Tensor,
    anchor: cute.Tensor,
    step: cute.Tensor,
    rows: cute.Tensor,
    rigid_step: cute.Tensor,
    settings: cute.Tensor,
    control: cute.Tensor,
    previous: cute.Tensor,
    state: cute.Tensor,
    data: cute.Tensor,
    inputs: cute.Tensor,
    mode: cute.Tensor,
    pose: cute.Tensor,
    points: cute.Tensor,
    basis: cute.Tensor,
    q: cute.Tensor,
    factors: cute.Tensor,
    delta: cute.Tensor,
    scalars: cute.Tensor,
    aligned: cute.Tensor,
    plane: cute.Tensor,
    body_anchor: cute.Tensor,
    motion: cute.Tensor,
    body_factor: cute.Tensor,
    curve: cute.Tensor,
    diagnostic: cute.Tensor,
    target: cute.Tensor,
    velocity: cute.Tensor,
    soft: cutlass.Int32,
    status: cute.Tensor,
):
    v = cute.arch.thread_idx()[0]
    if v < cute.size(pose, mode=[1]) and status[0, 2] == 0:
        for k in cutlass.range_constexpr(12):
            body_anchor[0, v, k] = (
                body_anchor[0, v, k] + motion[0, v, k] * body_factor[0, v]
            )
    if v < cute.size(q, mode=[1]):
        update_point(
            TransitionPhase.ANCHOR_ACCEPT.value,
            v,
            0,
            diagnostic,
            aligned,
            anchor,
            delta,
            factors,
            header,
            q,
            scalars,
            status,
            target,
            trial,
            velocity,
            plane,
        )
    cute.arch.sync_threads()
    if v >= soft and v < cute.size(q, mode=[1]):
        _surface_point(
            SurfacePhase.ANCHOR.value,
            12,
            v - soft,
            0,
            points,
            body_anchor,
            motion,
            curve,
            header,
            q,
            delta,
            aligned,
            scalars,
            anchor,
        )
    cute.arch.sync_threads()
    correct = policy
    if policy == 4:
        correct = cutlass.Int32(2) if counter[0] == 1 else cutlass.Int32(0)
    for chunk in cutlass.range(cute.ceil_div(control[0, 1], 256)):
        row = chunk * 256 + cute.arch.thread_idx()[0]
        if row < control[0, 1]:
            slot = rows[0, row]
            previous[0, row] = slot
            dx, rejected, normal, force, accepted, x, old_force, raw = local_arrays(8)
            for k in cutlass.range_constexpr(3):
                dx[k], rejected[k], normal[k] = 0.0, 0.0, state[0, slot, 4 + k]
                x[k], old_force[k] = 0.0, state[0, slot, k]
            for corner in cutlass.range_constexpr(4):
                v = inputs[0, slot, corner].bitcast(cutlass.Int32)
                if v >= 0:
                    w = inputs[0, slot, 4 + corner]
                    for k in cutlass.range_constexpr(3):
                        pos = trial[0, v, k]
                        x[k] += w * pos
                        if correct != 0:
                            rejected[k] += w * (anchor[0, v, k] - pos)
                        d = rigid_step[v - soft, k] if v >= soft else step[v, k, 0]
                        dx[k] += w * d
            depth = data[0, 15, slot] - dot(normal, x)
            kn = state[0, slot, 3]
            if dot(old_force, normal) + kn * depth > 0:
                kn += settings[0, 5] * max(depth, 0.0)
            state[0, slot, 3] = kn
            if not cute.math.isfinite(kn):
                cute.arch.atomic_or(
                    status.iterator + 2 * status.stride[1], cutlass.Int32(2)
                )
            for k in cutlass.range_constexpr(3):
                force[k] = inputs[0, slot, 8 + k]
                for j in cutlass.range_constexpr(3):
                    force[k] -= inputs[0, slot, 11 + sym_index(k, j, 3)] * dx[j]
                raw[k] = force[k]
                accepted[k] = force[k]
                if correct != 0:
                    for j in cutlass.range_constexpr(3):
                        accepted[k] -= (
                            inputs[0, slot, 11 + sym_index(k, j, 3)] * rejected[j]
                        )
            mu = data[0, 12, slot]
            project_recovered_force(normal, mu, force)
            if correct != 0 and dot(rejected, rejected) > 0:
                fn = max(0.0, dot(normal, force))
                if correct == 2:
                    project_recovered_force(normal, mu, accepted)
                fa = dot(normal, accepted)
                for k in cutlass.range_constexpr(3):
                    accepted[k] -= fa * normal[k]
                if correct == 6:
                    # Bound only the magnitude of trial friction by the accepted slip response.
                    trial_fn = dot(raw, normal)
                    for k in cutlass.range_constexpr(3):
                        force[k] = raw[k] - trial_fn * normal[k]
                    scale = min(
                        1.0,
                        min(mu * fn, cute.math.sqrt(dot(accepted, accepted)))
                        / max(cute.math.sqrt(dot(force, force)), 1e-30),
                    )
                    for k in cutlass.range_constexpr(3):
                        force[k] = fn * normal[k] + scale * force[k]
                if correct == 2:
                    for k in cutlass.range_constexpr(3):
                        force[k] = fa * normal[k] + accepted[k]
            for k in cutlass.range_constexpr(3):
                inputs[0, slot, 17 + k] = force[k]
                state[0, slot, k] = force[k]
                if not cute.math.isfinite(force[k]):
                    cute.arch.atomic_or(
                        status.iterator + 2 * status.stride[1], cutlass.Int32(2)
                    )
            if dot(force, normal) > 0:
                state[0, slot, 7] = 1.0
            else:
                state[0, slot, 7] *= EPISODE_DECAY


@cute.jit
def recover(
    policy: cutlass.Int32,
    counter: cute.Tensor,
    header: cute.Tensor,
    trial: cute.Tensor,
    anchor: cute.Tensor,
    step: cute.Tensor,
    rows: cute.Tensor,
    rigid_step: cute.Tensor,
    settings: cute.Tensor,
    control: cute.Tensor,
    previous: cute.Tensor,
    state: cute.Tensor,
    data: cute.Tensor,
    inputs: cute.Tensor,
    mode: cute.Tensor,
    pose: cute.Tensor,
    points: cute.Tensor,
    basis: cute.Tensor,
    q: cute.Tensor,
    factors: cute.Tensor,
    delta: cute.Tensor,
    scalars: cute.Tensor,
    aligned: cute.Tensor,
    plane: cute.Tensor,
    body_anchor: cute.Tensor,
    motion: cute.Tensor,
    body_factor: cute.Tensor,
    curve: cute.Tensor,
    diagnostic: cute.Tensor,
    target: cute.Tensor,
    velocity: cute.Tensor,
    soft: cutlass.Int32,
    status: cute.Tensor,
    stream: cuda.CUstream,
):
    _recover(
        policy,
        counter,
        header,
        trial,
        anchor,
        step,
        rows,
        rigid_step,
        settings,
        control,
        previous,
        state,
        data,
        inputs,
        mode,
        pose,
        points,
        basis,
        q,
        factors,
        delta,
        scalars,
        aligned,
        plane,
        body_anchor,
        motion,
        body_factor,
        curve,
        diagnostic,
        target,
        velocity,
        soft,
        status,
    ).launch(grid=[1, 1, 1], block=[256, 1, 1], stream=stream)


def install(s, model, correct, libdir, *, export=False):
    from shared_scenes import gpu

    h, g, c, b = s.contact.history, s.integration, s.contact, s.contact.body
    assert (
        not s.point_calls
        and s.contact.mesh_contacts
        and s.joint is None
        and s.joint_acceptance is None
    )
    assert g.trial.shape[0] == 1 and s.assembly.data.body_dofs == 12
    assert not model.analytic_collision and not c.area_enabled and s.outer_finish_call
    rigid_step = gpu.empty((g.positions.shape[1] - model.soft_vertex_count, 3))
    args = (
        int(correct),
        s._sweep_counter.as_cute(0),
        g.integers.as_cute(1),
        g.trial.as_cute(2),
        g.anchor.as_cute(2),
        s.assembly.data.displacement.as_cute(2),
        h.rows.as_cute(1),
        rigid_step.as_cute(1),
        g.settings.as_cute(1),
        h.control.as_cute(1),
        h.previous.as_cute(1),
        h.state.as_cute(2),
        h.data.as_cute(2),
        c.inputs.as_cute(2),
        b.mode.as_cute(0),
        b.trial.as_cute(2),
        b.points.as_cute(2),
        b.basis.as_cute(3),
        g.positions.as_cute(2),
        g.factors.as_cute(1),
        g.displacement.as_cute(2),
        g.scalars.as_cute(1),
        g.aligned.as_cute(2),
        s.plane_table.as_cute(2),
        b.anchor.as_cute(2),
        b.motion.as_cute(2),
        b.factor.as_cute(1),
        b.curve.as_cute(2),
        s.assembly.data.diagnostic.as_cute(1),
        g.target.as_cute(2),
        g.velocity.as_cute(2),
        model.soft_vertex_count,
        g.status.as_cute(1),
    )
    from recovery_vertex import prepare

    complete = s.complete
    plane = complete.plane
    prep_args = (
        g.positions.as_cute(2),
        g.displacement.as_cute(2),
        g.factors.as_cute(1),
        g.integers.as_cute(1),
        g.scalars.as_cute(1),
        g.status.as_cute(1),
        complete.cursor.as_cute(1),
        complete.degrees.as_cute(1),
        complete.local.error.as_cute(0),
        h.control.as_cute(1),
        plane.counts.as_cute(0),
        plane.active.as_cute(2),
        plane.depth.as_cute(2),
        plane.previous_normals.as_cute(2),
        plane.recovered.as_cute(3),
        plane.state.as_cute(3),
        plane.table.as_cute(2),
        s.assembly.data.displacement.as_cute(2),
        rigid_step.as_cute(1),
        b.mode.as_cute(0),
        b.trial.as_cute(2),
        b.points.as_cute(2),
        b.basis.as_cute(3),
        g.anchor.as_cute(2),
        g.trial.as_cute(2),
        b.anchor.as_cute(2),
        b.motion.as_cute(2),
        b.factor.as_cute(1),
        b.curve.as_cute(2),
        g.aligned.as_cute(2),
        s.assembly.data.diagnostic.as_cute(1),
        g.target.as_cute(2),
        g.velocity.as_cute(2),
        g.gravity.as_cute(1),
        b.committed.as_cute(2),
        b.prior.as_cute(2),
        b.target.as_cute(2),
        b.velocity.as_cute(2),
        b.inertia.as_cute(2),
        b.force.as_cute(2),
        b.parameters.as_cute(2),
        model.soft_vertex_count,
        h.rows.shape[1],
    )
    assert g.positions.shape[1] <= 256
    libdir.mkdir(parents=True, exist_ok=True)
    lib = libdir / "mesh_history.so"
    symbols = (
        ("recover_history", recover, args),
        ("prepare_history", prepare, prep_args),
    )
    if export:
        for name, func, params in symbols:
            binary = cute.compile(
                func,
                *params,
                cuda.CUstream(0),
                options="--gpu-arch sm_89 --opt-level 2",
            )
            binary.export_to_c(str(libdir), name)
        return
    module = load_module(str(lib))
    launch = gpu.BoundLaunch(module["recover_history"], *args)
    assert len(s.before_outer) == 2 and not s.joint_acceptance
    prepare_step = gpu.BoundLaunch(module["prepare_history"], *prep_args)
    plane_recovery = s.contact_recovery.calls[1:]
    plain = (
        gpu.BoundLaunch(module["recover_history"], 0, *args[1:])
        if correct == 4
        else launch
    )
    committed = (
        gpu.BoundLaunch(module["recover_history"], 2, *args[1:])
        if correct == 4
        else launch
    )
    remaining = 0
    advance = s.advance

    def advance_frame(sweeps, initial_dat=True):
        nonlocal remaining
        remaining = sweeps
        return advance(sweeps, initial_dat=initial_dat)

    if correct == 4:
        s.advance = advance_frame

    def finish():
        nonlocal remaining
        if s.linesearch is not None:
            s.linesearch()
        for recover_plane in plane_recovery:
            recover_plane()
        prepare_step()
        s.dat.advance(False)
        if correct == 4 and not gpu.is_current_stream_capturing():
            remaining -= 1
            (committed if remaining == 0 else plain)()
        else:
            launch()

    s.finish_outer = finish
    return module


if __name__ == "__main__":
    import argparse
    from shared_scenes import fr, SANDWICH

    cli = argparse.ArgumentParser(
        description="Export two native objects for the experiment's CMake target."
    )
    cli.add_argument("--export", required=True, type=Path)
    directory = cli.parse_args().export
    model = fr.Model.load(SANDWICH)
    simulation = fr.Simulation(
        [model],
        dt=0.01,
        sweeps=20,
        gravity=(0, 0, -9.81),
        cache_capacity=16384,
        solver_options=fr.SolverSettings(
            inner=10, linesearch=True, affine_bodies=True, dat_max_passes=8
        ),
    )
    install(simulation.solvers[0], model, 0, directory, export=True)
