"""GPU ST-FLIP with optional gas transport and iterative mesh coupling."""

from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import disjoint_base

from enjade.backend import runtime as gpu

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from enjade.api.device_run import Controller, DeviceRunAlgo
    from enjade.api.rod import CudaRod
    from enjade.api.simulation import Simulation


from enjade.domains.fluid.stflip import FlowKernels, STFLIPSettings


@disjoint_base
class STFLIP(FlowKernels["CudaRod"]):
    """Independent MAC pressure grid. SI units, equal particle volumes, water density 1000.

    The default staggered solve returns impulses to the next predictor.
    For multiple iterations replay one step from a common checkpoint and
    inject the relaxed impulse into the current predictor instead.
    """

    _bound = False
    solid: DeviceRunAlgo | None

    def __init__(
        self,
        x: ArrayLike,
        v: ArrayLike,
        settings: STFLIPSettings,
        *,
        simulation: Simulation | None = None,
        controller: Controller | None = None,
        rod: CudaRod | None = None,
    ):
        if rod is not None:
            if (
                simulation is not None
                or rod.simulation is None
                or controller is not None
                or settings.coupling_iterations != 1
            ):
                raise ValueError(
                    "Bind a CudaRod with its contact world for staggered coupling"
                )
            rod.check_bindings()
            simulation = rod.simulation
        if simulation is None and controller is not None:
            raise ValueError("A controller requires a simulation")
        if simulation is not None and (
            len(simulation.worlds) != 1 or abs(simulation.dt - settings.dt) > 1e-8
        ):
            raise ValueError("Use one world with the same time step")
        self.simulation = simulation
        super().__init__(
            x, v, settings, simulation.world if simulation is not None else None, rod
        )
        self.bind_step(simulation, controller)

    @property
    def world(self):
        return self.simulation.world if self.simulation is not None else None

    def bind_step(
        self, simulation: Simulation | None, controller: Controller | None = None
    ):
        if self.solid_positions is not None:
            from enjade.interactions.fluid_solid import FluidCoupling

            assert simulation is not None and simulation.world.mesh_budget is not None
            self.coupling = FluidCoupling(
                simulation.world, self, simulation.world.mesh_budget
            )
        from enjade.api.domain_bindings import bind_checkpoint

        if simulation is not None:
            if self.rod is None:
                self.solid = simulation.capture_run(controller=controller)
            self.capture_generation = simulation.capture_generation
        self.handle = gpu.Graph()
        self.handle.capture(self.record_step)
        bind_checkpoint(simulation, 0, self)

    def is_current(self):
        return (
            self.simulation is not None
            and self.simulation.capture_generation is self.capture_generation
            and (self.rod is None or self.rod.simulation is self.simulation)
        )

    def reset(self):
        if self.rod is not None:
            self.rod.check_bindings(resetting=True)
        self.acquire(resetting=True)
        sim = self.simulation
        if self.solid is not None:
            self.solid.reset()
        elif sim is not None:
            if self.rod is not None:
                self.rod.reset()
            else:
                sim.reset()
            if not self.is_current():
                self.bind_solid(sim.world)
                self.allocate_grid(sim.world)
                self.bind_step(sim)
        if self.rod is not None:
            self.note_rod_frame(self.rod.frames)
        self.reset_fields()

    def _replay_pair(self) -> None:
        if self.rod is not None:
            self.rod.step()
            self.note_rod_frame(self.rod.frames)
        else:
            assert self.solid is not None
            self.solid.launch(1)
        self.handle.replay()

    def step(self):
        from enjade.execution.scheduler.materials import advance_coupled

        self.acquire()
        if self.solid_positions is None:
            self.handle.replay()
            return
        advance_coupled(self, self._replay_pair, managed=False)
