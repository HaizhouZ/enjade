"""Public configuration changes must leave a live simulation usable on rejection."""

from operator import methodcaller

import pytest
from contracts.scenes import particles
from hypothesis import example, given
from hypothesis import strategies as st
from solver_helpers import cloth

from enjade import SceneCfg, Simulation, SimulationCfg, SolverSettings
from enjade.api import _compile


@given(
    st.booleans()
    | st.floats()
    | st.integers(max_value=0)
    | st.integers(min_value=2**31)
)
@example(float("nan"))
@example(2**31)
def test_invalid_budgets_rejected_before_device_setup(value: float):
    model = SceneCfg()
    with pytest.raises(ValueError, match="sweeps"):
        cfg = methodcaller("__call__", sweeps=value)(SimulationCfg)
        Simulation(model, cfg=cfg)


@pytest.mark.filterwarnings("error")
def test_failed_updates_are_atomic():
    grid = _compile.mesh([], mpm=particles())
    grid.contact.normal_form = "minmap"
    unsupported = SolverSettings(pcg_radius=1, hybrid_dat_coordinates=None)
    cfg = SimulationCfg(dt=0.001, sweeps=5, solver=SolverSettings())
    sim = Simulation(grid, cfg=cfg, num_envs=2)
    from enjade.execution.settings import validate_solver_configuration

    validate_solver_configuration([cloth(5), grid], SolverSettings())
    worlds, solvers = tuple(sim.worlds), tuple(sim.execution.solvers)
    with pytest.raises(ValueError, match="block Jacobi"):
        sim.solver_options = unsupported
    assert sim.solver_options == cfg.solver and sim.device_run is None
    assert tuple(sim.worlds) == worlds and tuple(sim.execution.solvers) == solvers
    sim.step()


def test_line_search_default():
    assert SimulationCfg().solver.linesearch
    assert not SolverSettings(linesearch=False).linesearch
    assert not SolverSettings.mesh_hybrid(linesearch=False).linesearch
