"""Public configuration changes must leave a live simulation usable on rejection."""
import pytest
from hypothesis import example, given, strategies as st

from contracts.scenes import particles
from enjade import Model, Simulation, SimulationCfg, SolverSettings
from enjade.model.scene import cloth


@given(st.booleans() | st.floats() | st.integers(max_value=0) | st.integers(min_value=2**31))
@example(float("nan"))
@example(2**31)
def test_invalid_budgets_rejected_before_device_setup(value):
    model = Model.__new__(Model)
    model.length_unit, model.mpm = "m", None
    with pytest.raises(ValueError, match="sweeps"):
        Simulation(model, cfg=SimulationCfg(sweeps=value))


@pytest.mark.filterwarnings("error")
def test_failed_updates_are_atomic():
    grid = Model.mesh([], mpm=particles())
    grid.contact.normal_form = "minmap"
    unsupported = SolverSettings(pcg_radius=1, hybrid_dat_coordinates=None)
    cfg = SimulationCfg(dt=.001, sweeps=5, solver=SolverSettings())
    sim = Simulation(grid, cfg=cfg, num_envs=2)
    Simulation._validate_solver_configuration([cloth(5), grid], SolverSettings())
    worlds, solvers = tuple(sim.worlds), tuple(sim._solvers)
    with pytest.raises(ValueError, match="block Jacobi"):
        sim.solver_options = unsupported
    assert sim.solver_options == cfg.solver and sim.device_run is None
    assert tuple(sim.worlds) == worlds and tuple(sim._solvers) == solvers
    sim.step()


def test_line_search_default():
    assert SimulationCfg().solver.linesearch
    assert not SolverSettings(linesearch=False).linesearch
    assert not SolverSettings.mesh_hybrid(linesearch=False).linesearch
