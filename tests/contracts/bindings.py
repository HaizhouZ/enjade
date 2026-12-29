"""Postconditions on published simulations. No frame or kernel instrumentation."""
from contextlib import contextmanager


def install(patch):
    from enjade import Simulation

    update = Simulation._solver_update

    @contextmanager
    def bound(sim, index=None, **kwargs):
        # Material migration completes after the inner solver publication.
        peers = [] if index is None else [
            (i, w, sim._solvers[i], sim.runtime_batches[i])
            for i, w in enumerate(sim.worlds) if i != index and w.has_solid
        ]
        with update(sim, index, **kwargs) as undo:
            yield undo
        for i, w, solver, batch in peers:
            assert sim.worlds[i] is w and sim._solvers[i] is solver and sim.runtime_batches[i] is batch
        schedule = sim._execution
        assert schedule.width == (len(sim.worlds) if sim.batch_execution == "concurrent" else 1)
        storage = set()
        solvers = iter(sim._solvers)
        for w, job, options in zip(sim.worlds, schedule.frames, sim.effective_pcg_options, strict=True):
            assert options.residual_forwarding == sim.pcg_options.residual_forwarding
            if w.model.bodies:
                assert w.body_dofs == (12 if sim.pcg_options.affine_bodies else 6)
                assert options.joint_dat == sim.pcg_options.joint_dat
                assert options.point_dat == sim.pcg_options.point_dat
            assert w.mesh_budget.concurrent == schedule.width
            assert (w.flow is not None) == (w.model.fluid is not None)
            assert not w.model.strands or w.rod is not None
            assert w.model.bonded is None or w.bonds is not None
            s = next(solvers) if w.has_solid else None
            assert job.args[1] is w and job.args[2] is s
            if s is not None:
                pcg = s.pcg
                assert s.assembly.world is w and pcg.assembly is s.assembly.data
                assert (s._mpm is not None) == (w in schedule.mpm) == (w.model.mpm is not None)
                assert pcg.residual_forwarding == schedule.settings[w].residual_forwarding == options.residual_forwarding
                assert ("pcr" in pcg.preconditioners) == (w.model.rod_sections is not None)
                assert ("multihop" in pcg.preconditioners) == (pcg.multihop is not None)
                assert pcg.blocks > 0 and s.dat.schedule and s.assembly_plan
            for buf in (w.flow.x if w.flow else None, w.rod.nodes if w.rod else None,
                        w.mpm.x if w.model.mpm is not None else None,
                        w.bonds._device.peak if w.bonds else None, s.pcg.assembly.solution if s else None):
                if buf is not None:
                    assert buf.data_ptr() not in storage
                    storage.add(buf.data_ptr())

    patch.setattr(Simulation, "_solver_update", bound)
