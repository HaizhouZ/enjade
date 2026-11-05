"""Fused transitions vs separately launched production stages on frozen state."""

import gc

import numpy as np

from tests.motosim.scenes import build, control
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as rt
from vertex_lab.model.data import TransitionPhase
from vertex_lab.solver.runtime import Simulation, SolverSettings


def compare(reference, candidate, before=None):
    tensors = []
    seen = set()
    for call in (*reference, *candidate):
        for value in call.args:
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
    sim = Simulation(
        [model.clone() for _ in range(worlds)], dt=meta["dt"],
        sweeps=meta["outer"], gravity=meta["gravity"], cache_capacity=262144,
        solver_options=SolverSettings(inner=meta["inner"], residual_forwarding=True),
    )
    sim.enable_graph()
    for frame in range(1, 121):
        for wi, world in enumerate(sim.worlds):
            control(world, "two_gripper_grasping", frame * meta["dt"])
            world.body_force[:, 0] = wi * 0.001
        sim.step()
    for owner in sim.solvers:
        body = owner.body_transition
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
                compare(reference, candidate)
        owner.assembly.data.diagnostic.zero_()
        analytic = owner.contact.world_group[0].model.analytic_collision
        separate = programs().solver.vertex.bind_kernel_vertex_complete(
            owner.complete, False, 128, analytic, 0
        )
        compare((separate, owner.contact.finish), (owner.outer_finish_call,),
                before=owner.plane.data.counts.zero_)
        dat = owner.dat
        detection = dat
        kernels = programs().contact.dat_refine
        separate_prepare = (kernels.bind_kernel_initialize_dat(dat),)
        if owner.contact.plane_count:
            separate_prepare += (kernels.bind_kernel_planes(detection, analytic),)
        compare(separate_prepare, dat.initializers)
    print(f"PASS W{worlds}: exact transitions, diagnostic gating, plane/mesh AL and DAT preparation", flush=True)


if __name__ == "__main__":
    for worlds in (1, 8):
        run(worlds)
        gc.collect()
