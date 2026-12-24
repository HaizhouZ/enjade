# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Frame boundaries and device control flow for the Newton iterations."""

from functools import partial

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu


def _control(counter, count, repeat, following=0):
    programs().solver.run.fixed_sweeps(
        counter.cute_pointer, count, repeat, following, gpu.current_stream().native_handle
    )


class OuterSchedule:
    def __init__(self):
        self.counter = gpu.empty(1, dtype=gpu.int32)
        self.loop_stream = gpu.conditional_stream()
        self.branch_stream = gpu.conditional_stream()
        self.exit_test = None

    def run(self, solver, sweeps):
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
                solver.solve_outer()
        if terminal:
            solver.prepare_outer(int(count == 0))
            solver.solve_outer(solver.final_accept)
        solver.commit_frame()

    def _capture(self, solver, count, exit_test):
        # Only a distinct response or an adaptive warm start needs another
        # solver body. A geometry-only difference can reuse the loop solve.
        regular, initial = solver.contact.response_calls
        solve_first = exit_test is not None or initial != regular
        refresh_ahead = not solve_first and solver.assembly_plan.first_differs
        if solve_first:
            solver.prepare_outer(1)
            solver.solve_outer()
        elif refresh_ahead:
            solver.refresh_outer(1)

        counter = self.counter if exit_test is None else exit_test.count
        start = partial(_control, counter, count - int(solve_first))
        with gpu.conditional(gpu.ConditionalMode.WHILE, self.loop_stream, start) as repeat:
            # The fused branch recovers mesh multipliers immediately after PCG.
            # Line search must scale the direction before any recovery, so keep
            # the conditional assembly but finish the solve outside its branches.
            capture_solve = solver.assembly_plan.capture_solve if solver.linesearch is None else None
            if capture_solve is not None:
                capture_solve(solver)
            else:
                if not refresh_ahead:
                    solver.refresh_outer(0)
                solver.assemble_outer(0)
                solver.solve_direction()
            if exit_test is not None:
                decide = partial(exit_test.decide, solver.pcg, count, repeat)
                with gpu.conditional(gpu.ConditionalMode.IF, self.branch_stream, decide):
                    solver.finish_outer()
            else:
                solver.finish_outer(mesh_recovered=capture_solve is not None)
                if refresh_ahead:
                    # Refresh only if the countdown requests another sweep.
                    follow = partial(_control, counter, 0, repeat)
                    with gpu.conditional(gpu.ConditionalMode.IF, self.branch_stream, follow):
                        solver.refresh_outer(0)
                else:
                    _control(counter, 0, repeat)
        if exit_test is not None:
            solver.finish_outer(solver.final_accept)
