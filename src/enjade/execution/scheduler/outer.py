# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Frame boundaries and device control flow for the Newton iterations."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import execution_kernels

if TYPE_CHECKING:
    from enjade.execution.dual_state_step import DualStateSolve
    from enjade.execution.scheduler.execution import OuterExit


def _direction(solver: DualStateSolve) -> None:
    """All solid operators contribute to one resident solve per direction."""
    solver.reset_predictor(False)
    rod = solver.section
    if rod is not None:
        rod.assemble()
    solver.pcg.solve()
    if solver.mpm_assembly is not None:
        solver.mpm_assembly.finish_solve()


def control(counter: gpu.Tensor, count: int, repeat: int, following: int = 0):
    execution_kernels().loop_control.kernel.run_fixed_sweeps(
        counter.cute_pointer,
        count,
        repeat,
        following,
        gpu.current_stream().native_handle,
    )


class OuterSchedule:
    def __init__(self) -> None:
        self.counter = gpu.empty(1, dtype=gpu.int32)
        self.loop_stream = gpu.conditional_stream()
        self.branch_stream = gpu.conditional_stream()
        self.exit_test: OuterExit | None = None

    def run(self, solver: DualStateSolve, sweeps: int) -> None:
        adaptive = self.exit_test is not None and sweeps > 2
        capture = gpu.is_current_stream_capturing()
        if adaptive and not capture:
            raise RuntimeError("Outer exit needs enable_graph or capture_run")

        solver.begin_frame()
        # A fixed budget reserves the terminal solve. Adaptive exit chooses
        # its terminal direction inside the loop, before multiplier recovery.
        terminal = solver.final_accept is not None and not adaptive
        count = sweeps - int(terminal)
        # Inline short, fixed sweeps to avoid a nested device loop per world.
        inline = solver.dat.schedule.inline(count, adaptive)
        if capture and count > 2 and solver.refinement is None and not inline:
            self._capture(solver, count, self.exit_test if adaptive else None)
        else:
            for outer in range(count):
                first = int(outer == 0)
                if solver.refinement is None:
                    solver.prepare_outer(first)
                else:
                    solver.refinement.prepare(outer, first)
                _direction(solver)
                solver.finish_outer()
        if terminal:
            solver.prepare_outer(int(count == 0))
            _direction(solver)
            solver.finish_outer(solver.final_accept)
        solver.commit_frame()

    def _capture(
        self, solver: DualStateSolve, count: int, exit_test: OuterExit | None
    ) -> None:
        # Only a distinct response or an adaptive warm start needs another
        # solver body. A geometry-only difference can reuse the loop solve.
        regular, initial = solver.contact.response_calls
        solve_first = exit_test is not None or initial != regular
        refresh_ahead = not solve_first and solver.assembly_plan.first_differs
        if solve_first:
            solver.prepare_outer(1)
            _direction(solver)
            solver.finish_outer()
        elif refresh_ahead:
            solver.refresh_outer(1)

        counter = self.counter if exit_test is None else exit_test.count
        start = partial(control, counter, count - int(solve_first))
        with gpu.conditional(
            gpu.ConditionalMode.WHILE, self.loop_stream, start
        ) as repeat:
            # Recover mesh multipliers only after line search scales the direction.
            branches = (
                solver.assembly_plan.capture_branches
                if solver.linesearch is None
                else None
            )
            if branches is None:
                if not refresh_ahead:
                    solver.refresh_outer(0)
                solver.assemble_outer(0)
                _direction(solver)
            else:
                stream, choose, calls = branches

                def solve(index: int):
                    calls[index]()
                    _direction(solver)
                    # Stable empty rows need no mesh force writeback.
                    if index:
                        for recover in solver.contact_recovery.mesh_calls:
                            recover()

                gpu.graph_switch(
                    stream, choose, tuple(partial(solve, i) for i in range(len(calls)))
                )
            if exit_test is not None:
                decide = partial(exit_test.decide, solver.pcg, count, repeat)
                with gpu.conditional(
                    gpu.ConditionalMode.IF, self.branch_stream, decide
                ):
                    solver.finish_outer()
            else:
                solver.finish_outer(mesh_recovered=branches is not None)
                if refresh_ahead:
                    # Refresh only if the countdown requests another sweep.
                    follow = partial(control, counter, 0, repeat)
                    with gpu.conditional(
                        gpu.ConditionalMode.IF, self.branch_stream, follow
                    ):
                        solver.refresh_outer(0)
                else:
                    control(counter, 0, repeat)
        if exit_test is not None:
            solver.finish_outer(solver.final_accept)
