"""Frozen whole-phase equivalence, including AL state and failure publication."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/motosim"]
import torch
from scenes import build, control
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def compare(reference, candidate, arguments):
    tensors = list(
        {id(x): x for x in arguments if isinstance(x, torch.Tensor)}.values()
    )
    saved = [x.clone() for x in tensors]
    reference()
    expected = [x.clone() for x in tensors]
    for x, value in zip(tensors, saved):
        x.copy_(value)
    candidate()
    for index, (x, value) in enumerate(zip(tensors, expected)):
        torch.testing.assert_close(
            x,
            value,
            rtol=0,
            atol=0,
            equal_nan=True,
            msg=lambda msg: f"argument {index}: {msg}",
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
                owner.transitions = {}
                try:
                    owner.transition(mode)
                finally:
                    owner.transitions = kernels

            compare(
                reference,
                lambda mode=mode: owner.transition(mode),
                owner.transition_args,
            )
    b.compact_local.pcg.diagnostic.zero_()

    def reference_finish():
        owner.complete.plane.counts.zero_()
        owner.completion["dual"](*owner.complete.args, 0)
        b.contact_slots.finish(False)

    compare(
        reference_finish,
        lambda: owner.outer_finish(*owner.finish_args),
        owner.finish_args,
    )

    dat = owner.retained_dat
    accept = dat.relative_accept
    assert accept.prepare is not None

    def reference_prepare():
        dat.reset(
            dat.batch.args[0].view(worlds, -1),
            dat.batch.storage["count"],
            dat.batch.search_cache.grouped.sizes,
        )
        accept.initialize()

    compare(
        reference_prepare,
        lambda: accept.prepare(*accept.prepare_args),
        accept.prepare_args,
    )
    print(
        f"PASS W{worlds}: exact transitions, failed-diagnostic gating, plane/mesh AL and DAT preparation",
        flush=True,
    )


if __name__ == "__main__":
    import gc

    for worlds in (1, 8):
        run(worlds)
        gc.collect()
        torch.cuda.empty_cache()
