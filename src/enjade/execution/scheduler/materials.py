"""Schedule material work around the shared solid sweep and frame clock."""

from __future__ import annotations

from typing import TYPE_CHECKING

from enjade.backend import runtime as gpu

if TYPE_CHECKING:
    from collections.abc import Callable

    from enjade.core.capabilities import FluidMotion, SolidFrame
    from enjade.execution.scheduler.execution import ExecutionSession, ScheduledWorld


def advance_frame(
    sim: ExecutionSession, world: ScheduledWorld, solver: SolidFrame | None
) -> None:
    """One world clock, shared by eager stepping and both graph recorders."""
    if solver is None:
        assert world.flow is not None
        world.flow.record_step()
    elif world.flow is None:
        solver.advance(sim.sweeps)
    else:
        advance_coupled(world.flow, lambda: solver.advance(sim.sweeps), managed=True)


def advance_coupled(
    flow: FluidMotion, solve: Callable[[], object], *, managed: bool
) -> None:
    """Replay one complete solid/fluid iteration from each accepted predictor."""
    assert flow.prev is not None and flow.now is not None
    flow.sync_boundary()
    flow.prev.copy_(flow.now)
    if flow.checkpoint:
        flow.checkpoint.save()
        assert flow.guess is not None
        flow.guess.zero_()
    if flow.iteration is not None:
        flow.iteration.zero_()

    def iteration(retry: bool):
        if retry:
            assert flow.checkpoint is not None and flow.guess is not None
            flow.checkpoint.restore()
            flow.apply_feedback(flow.guess)
        solve()
        if managed:
            flow.record_step()

    if flow.iteration is not None and managed and gpu.is_current_stream_capturing():
        iteration(False)
        with gpu.conditional(
            gpu.ConditionalMode.WHILE, flow.iter_stream, flow.residual_handle
        ) as handle:
            iteration(True)
            flow.residual_handle(handle)
    else:
        for k in range(flow.settings.coupling_iterations):
            trial = k + 1 < flow.settings.coupling_iterations
            iteration(k > 0)
            if not managed:
                flow.note_iterations(k + 1)
            if flow.iteration is not None:
                flow.residual_handle(0)
                if not trial:
                    break
                residual = flow.last_relative_residual
                if (
                    residual is not None
                    and residual <= flow.settings.coupling_tolerance
                ):
                    break
    # The predictor already consumed the previous guess. Only the
    # unconsumed residual remains to balance total momentum.
    feedback = flow.residual if flow.checkpoint else flow.impulse
    assert feedback is not None
    flow.apply_feedback(feedback)
