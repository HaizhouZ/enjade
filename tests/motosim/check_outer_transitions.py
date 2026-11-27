"""Fused transitions vs separately launched production stages on frozen state."""

from functools import partial
import gc

import numpy as np
from cutlass import cute
import cuda.bindings.driver as cuda

from tests.motosim.scenes import build, control
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as rt
from vertex_lab.model.data import TransitionPhase
from vertex_lab.solver.runtime import Simulation, SolverSettings


def compare(owner, reference, candidate, before=None):
    groups = (owner.integration, owner.body_transition.data, owner.assembly.data,
              owner.plane.data, owner.contact.history, owner.contact, owner.complete, owner.complete.local,
              owner.dat.candidates, owner.dat.iteration, owner.dat.search_data, owner.dat.body)
    tensors = []
    seen = set()
    for group in groups:
        for value in vars(group).values():
            if isinstance(value, rt.Tensor):
                key = (value.data_ptr(), tuple(value.shape), str(value.dtype))
                if key not in seen:
                    tensors.append(value)
                    seen.add(key)
    if before is not None:
        before()
    saved = [x.clone() for x in tensors]
    for call in reference:
        call()
    expected = [x.clone() for x in tensors]
    for x, value in zip(tensors, saved):
        x.copy_(value)
    for call in candidate:
        call()
    for index, (x, value) in enumerate(zip(tensors, expected)):
        np.testing.assert_allclose(x.numpy(), value.numpy(), rtol=0, atol=0,
                                   equal_nan=True, err_msg=f"argument {index}")
    for x, value in zip(tensors, saved):
        x.copy_(value)


def run(worlds):
    model, meta = build("two_gripper_grasping")
    dt, outer, inner = meta["dt"], meta["outer"], meta["inner"]
    assert isinstance(dt, (float, int))
    assert isinstance(outer, int) and isinstance(inner, int)
    sim = Simulation(
        [model.clone() for _ in range(worlds)], dt=dt,
        sweeps=outer, gravity=meta["gravity"], cache_capacity=262144,
        solver_options=SolverSettings(inner=inner, residual_forwarding=True),
    )
    sim.enable_graph()
    for frame in range(1, 121):
        for wi, world in enumerate(sim.worlds):
            control(world, "two_gripper_grasping", frame * dt)
            world.body_force[:, 0] = wi * 0.001
        sim.step()
    for owner in sim.solvers:
        body = owner.body_transition
        assert body is not None
        assert owner.outer_finish_call is not None
        for failed in (False, True):
            owner.assembly.data.diagnostic[:, 0] = int(failed)
            for mode, candidate in owner.transitions.items():
                reference = owner.states[mode]
                if mode != TransitionPhase.TRIAL_BIND:
                    reference += (body.states[mode.value],)
                    if mode == TransitionPhase.TRIAL:
                        reference += body.trial_calls
                    elif mode == TransitionPhase.ANCHOR_BIND:
                        reference += body.curve_calls
                    elif mode == TransitionPhase.ANCHOR_ACCEPT:
                        reference += body.anchor_calls
                compare(owner, reference, candidate)
        owner.assembly.data.diagnostic.zero_()
        analytic = owner.contact.world_group[0].model.analytic_collision
        separate = partial(programs().solver.vertex.vertex_complete(False, 128, analytic, 0),
            None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            cute.runtime.from_dlpack(owner.complete.cursor).mark_layout_dynamic(leading_dim=owner.complete.cursor.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.degrees).mark_layout_dynamic(leading_dim=owner.complete.degrees.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.aligned).mark_layout_dynamic(leading_dim=owner.integration.aligned.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.anchor).mark_layout_dynamic(leading_dim=owner.integration.anchor.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.displacement).mark_layout_dynamic(leading_dim=owner.integration.displacement.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.factors).mark_layout_dynamic(leading_dim=owner.integration.factors.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.gravity).mark_layout_dynamic(leading_dim=owner.integration.gravity.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.integers).mark_layout_dynamic(leading_dim=owner.integration.integers.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.positions).mark_layout_dynamic(leading_dim=owner.integration.positions.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.scalars).mark_layout_dynamic(leading_dim=owner.integration.scalars.ndim - 1),
            cute.runtime.from_dlpack(owner.integration.status).mark_layout_dynamic(leading_dim=owner.integration.status.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.local.error).mark_layout_dynamic(leading_dim=owner.complete.local.error.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.plane.active).mark_layout_dynamic(leading_dim=owner.complete.plane.active.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.plane.counts).mark_layout_dynamic(leading_dim=owner.complete.plane.counts.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.plane.depth).mark_layout_dynamic(leading_dim=owner.complete.plane.depth.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.plane.previous_normals).mark_layout_dynamic(leading_dim=owner.complete.plane.previous_normals.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.plane.recovered).mark_layout_dynamic(leading_dim=owner.complete.plane.recovered.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.plane.state).mark_layout_dynamic(leading_dim=owner.complete.plane.state.ndim - 1),
            cute.runtime.from_dlpack(owner.complete.plane.table).mark_layout_dynamic(leading_dim=owner.complete.plane.table.ndim - 1),
            cuda.CUstream(rt.current_stream().cuda_stream))
        compare(owner, (separate, owner.contact.finish), (owner.outer_finish_call,),
                before=owner.plane.data.counts.zero_)
        dat = owner.dat
        detection = dat
        kernels = programs().contact.dat_refine
        separate_prepare = (partial(kernels.initialize_dat,
            cute.runtime.from_dlpack(dat.candidates.ActiveCount).mark_layout_dynamic(leading_dim=dat.candidates.ActiveCount.ndim - 1),
            cute.runtime.from_dlpack(dat.integration.integers).mark_layout_dynamic(leading_dim=dat.integration.integers.ndim - 1),
            cute.runtime.from_dlpack(dat.integration.status).mark_layout_dynamic(leading_dim=dat.integration.status.ndim - 1),
            cute.runtime.from_dlpack(dat.iteration.Caps).mark_layout_dynamic(leading_dim=dat.iteration.Caps.ndim - 1),
            cute.runtime.from_dlpack(dat.iteration.Next).mark_layout_dynamic(leading_dim=dat.iteration.Next.ndim - 1),
            cute.runtime.from_dlpack(dat.iteration.Previous).mark_layout_dynamic(leading_dim=dat.iteration.Previous.ndim - 1),
            cute.runtime.from_dlpack(dat.search_data.Sizes).mark_layout_dynamic(leading_dim=dat.search_data.Sizes.ndim - 1),
            cuda.CUstream(rt.current_stream().cuda_stream)),)
        if owner.contact.plane_count:
            separate_prepare += (partial(kernels.planes(analytic),
                cute.runtime.from_dlpack(dat.body.anchor).mark_layout_dynamic(leading_dim=dat.body.anchor.ndim - 1),
                cute.runtime.from_dlpack(dat.body.curve).mark_layout_dynamic(leading_dim=dat.body.curve.ndim - 1),
                cute.runtime.from_dlpack(dat.body.motion).mark_layout_dynamic(leading_dim=dat.body.motion.ndim - 1),
                cute.runtime.from_dlpack(dat.candidates.I).mark_layout_dynamic(leading_dim=dat.candidates.I.ndim - 1),
                cute.runtime.from_dlpack(dat.integration.displacement).mark_layout_dynamic(leading_dim=dat.integration.displacement.ndim - 1),
                cute.runtime.from_dlpack(dat.integration.factors).mark_layout_dynamic(leading_dim=dat.integration.factors.ndim - 1),
                cute.runtime.from_dlpack(dat.integration.scalars).mark_layout_dynamic(leading_dim=dat.integration.scalars.ndim - 1),
                cute.runtime.from_dlpack(dat.iteration.Caps).mark_layout_dynamic(leading_dim=dat.iteration.Caps.ndim - 1),
                cute.runtime.from_dlpack(dat.iteration.Next).mark_layout_dynamic(leading_dim=dat.iteration.Next.ndim - 1),
                cute.runtime.from_dlpack(dat.plane_data.table).mark_layout_dynamic(leading_dim=dat.plane_data.table.ndim - 1),
                dat.plane_count,
                len(owner.contact.world_group[0].model.bodies),
                cuda.CUstream(rt.current_stream().cuda_stream)),)
        compare(owner, separate_prepare, dat.initializers)
    print(f"PASS W{worlds}: exact transitions, diagnostic gating, plane/mesh AL and DAT preparation", flush=True)


if __name__ == "__main__":
    for worlds in (1, 8):
        run(worlds)
        gc.collect()
