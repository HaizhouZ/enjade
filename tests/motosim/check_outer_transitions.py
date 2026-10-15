"""Frozen whole-phase equivalence, including AL state and failure publication."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/motosim"]
import numpy as np
from vertex_lab.common import runtime as rt
from scenes import build, control
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.aot.backend import jit
from vertex_lab.solver.vertex_kernels import vertex_complete_program


def compare(reference, candidate, arguments):
    tensors = list({id(x): x for x in arguments if isinstance(x, rt.Tensor)}.values())
    saved = [x.clone() for x in tensors]
    reference()
    expected = [x.clone() for x in tensors]
    for x, value in zip(tensors, saved):
        x.copy_(value)
    candidate()
    for index, (x, value) in enumerate(zip(tensors, expected)):
        np.testing.assert_allclose(
            x.numpy(),
            value.numpy(),
            rtol=0,
            atol=0,
            equal_nan=True,
            err_msg=f"argument {index}",
        )
    for x, value in zip(tensors, saved):
        x.copy_(value)


def run(worlds):
    model, meta = build("two_gripper_grasping")
    sim = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=meta["dt"],
        sweeps=meta["outer"],
        gravity=meta["gravity"],
        cache_capacity=262144,
    )
    install_dual_state_local_pcg(sim, meta["inner"], residual_forwarding=True)
    sim.enable_graph()
    for frame in range(1, 121):
        for wi, w in enumerate(sim.worlds):
            control(w, "two_gripper_grasping", frame * meta["dt"])
            w.body_force[:, 0] = wi * 0.001
        sim.step()
    owner = sim.runtime_batches[0].nonlocal_step
    b = owner.batch
    kernels = owner.transitions
    assert kernels and owner.outer_finish is not None
    for failed in (False, True):
        if failed:
            b.compact_local.pcg.diagnostic[:, 0] = 1
        for mode in kernels:

            def reference(mode=mode):
                owner.state(mode)
                bodies = owner.bodies
                body_mode = dict(
                    trial_step="trial",
                    anchor_bind="motion",
                    anchor_accept="anchor",
                    commit="commit",
                )[mode]
                bodies.state(body_mode)
                if mode == "trial_step":
                    bodies.publish(bodies.trial, owner.trial)
                elif mode == "anchor_bind":
                    bodies.publish(bodies.anchor, owner.anchor, curve=True)
                elif mode == "anchor_accept":
                    bodies.publish(bodies.anchor, owner.anchor)

            compare(
                reference,
                lambda mode=mode: owner.transition(mode),
                owner.transitions[mode][1],
            )
    b.compact_local.pcg.diagnostic.zero_()
    # Compile the unfused reference only here; production has no dual-only stage.
    reference_dual = jit(vertex_complete_program)("dual", 128, False)

    def reference_finish():
        owner.complete.plane.counts.zero_()
        reference_dual(*owner.complete.args)
        b.contact_slots.finish()

    compare(
        reference_finish,
        lambda: owner.outer_finish(*owner.finish_args),
        owner.finish_args,
    )

    dat = owner.retained_dat
    accept = dat.relative_accept
    assert accept.prepare is not None

    def reference_prepare():
        accept.initialize_counts_kernel()
        accept.initialize()

    compare(reference_prepare, accept.prepare, accept.prepare.args)
    print(
        f"PASS W{worlds}: exact transitions, failed-diagnostic gating, plane/mesh AL and DAT preparation",
        flush=True,
    )


if __name__ == "__main__":
    import gc

    for worlds in (1, 8):
        run(worlds)
        gc.collect()
