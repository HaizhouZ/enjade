"""Postconditions on published simulations. No frame or kernel instrumentation."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pytest import MonkeyPatch

    from enjade.api.simulation import Simulation
    from enjade.backend import runtime as gpu


def install(patch: MonkeyPatch):
    from enjade.api import bindings
    from enjade.solver.pcg.pcg_step import PCGAlgo

    update = bindings.solver_update

    @contextmanager
    def bound(
        sim: Simulation,
        index: int | None = None,
        *,
        undo: list[tuple[gpu.Tensor, gpu.Tensor]] | None = None,
    ) -> Generator[list[tuple[gpu.Tensor, gpu.Tensor]] | None, None, None]:
        # Material migration completes after the inner solver publication.
        peers = (
            []
            if index is None
            else [
                (i, w, sim.execution.solvers[i], sim.runtime_batches[i])
                for i, w in enumerate(sim.worlds)
                if i != index and w.has_solid
            ]
        )
        with update(sim, index, undo=undo) as journal:
            yield journal
        for i, w, solver, batch in peers:
            assert (
                sim.worlds[i] is w
                and sim.execution.solvers[i] is solver
                and sim.runtime_batches[i] is batch
            )
        schedule = sim.execution
        assert schedule.width == (
            len(sim.worlds) if sim.batch_execution == "concurrent" else 1
        )
        assert sim.pcg_options is not None
        storage: set[int] = set()
        solvers = iter(sim.execution.solvers)
        for w, job, options in zip(
            sim.worlds, schedule.frames, sim.effective_pcg_options, strict=True
        ):
            assert options.residual_forwarding == sim.pcg_options.residual_forwarding
            if w.model.bodies:
                assert w.body_dofs == (12 if sim.pcg_options.affine_bodies else 6)
                assert options.joint_dat == sim.pcg_options.joint_dat
                assert options.point_dat == sim.pcg_options.point_dat
            assert w.mesh_budget is not None
            assert w.mesh_budget.concurrent == schedule.width
            assert (w.flow is not None) == (w.model.fluid is not None)
            assert not w.model.strands or w.rod is not None
            s = next(solvers) if w.has_solid else None
            assert isinstance(job, partial)
            assert job.args[1] is w and job.args[2] is s
            if s is not None:
                pcg = s.pcg
                assert isinstance(pcg, PCGAlgo)
                assert (
                    s.assembly.budget is w.mesh_budget
                    and pcg.assembly is s.assembly.data
                )
                assert s.section is w.rod and not hasattr(s.assembly, "world")
                assert (
                    (s.mpm_assembly is not None)
                    == (w in schedule.mpm)
                    == (w.model.mpm is not None)
                )
                assert (
                    pcg.residual_forwarding
                    == schedule.settings[w].residual_forwarding
                    == options.residual_forwarding
                )
                assert ("pcr" in pcg.preconditioners) == (
                    w.model.rod_sections is not None
                )
                assert ("multihop" in pcg.preconditioners) == (pcg.multihop is not None)
                assert pcg.blocks > 0 and s.dat.schedule and s.assembly_plan
            if w.model.mpm is not None:
                assert w.mpm is not None
            for buf in (
                w.flow.x if w.flow else None,
                w.rod.nodes if w.rod else None,
                w.mpm.x if w.model.mpm is not None and w.mpm is not None else None,
                s.pcg.assembly.solution if s else None,
            ):
                if buf is not None:
                    assert buf.data_ptr() not in storage
                    storage.add(buf.data_ptr())

    patch.setattr(bindings, "solver_update", bound)
