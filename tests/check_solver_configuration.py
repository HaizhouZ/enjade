"""Rejected solver configurations leave the installed simulation untouched."""
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vertex_lab.solver.runtime import Simulation, SolverSettings


def model(form, mpm=None):
    return SimpleNamespace(contact=SimpleNamespace(normal_form=form), mpm=mpm, length_unit="m")


def simulation(models, options):
    sim = Simulation.__new__(Simulation)
    sim.worlds = [SimpleNamespace(model=m) for m in models]
    sim.pcg_options = options
    sim.device_run = object()
    sim.graph = None
    sim.time = 0
    sim.length_unit = "m"
    sim.runtime_batches = []
    return sim


def rejected(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("unsupported configuration was accepted")


def main():
    options = SolverSettings()
    Simulation._validate_solver_configuration([model("fb")], options)
    Simulation._validate_solver_configuration([model("al", object())], options)
    Simulation._validate_solver_configuration([model("al")], SolverSettings(outer_atol=1e-3))
    sim = simulation([model("fb")], options)
    world, device = sim.worlds[0], sim.device_run
    rejected(lambda: sim.install_pcg(SolverSettings(outer_atol=1e-3)))
    assert sim.pcg_options is options and sim.worlds[0] is world and sim.device_run is device
    try:
        SolverSettings(coupled_contact=True)
    except TypeError:
        pass
    else:
        raise AssertionError("removed coupled_contact option was accepted")
    rejected(lambda: sim.replace_world(0, model("fb", object()), None, None))
    assert sim.pcg_options is options and sim.worlds[0] is world and sim.device_run is device

    # Preserve the existing mixed-world restriction and the AL/MPM affine restriction.
    sim = simulation([model("al", object())], SolverSettings())
    world, device, options = sim.worlds[0], sim.device_run, sim.pcg_options
    rejected(lambda: sim.install_pcg(SolverSettings(affine_bodies=True)))
    assert sim.pcg_options is options and sim.worlds[0] is world and sim.device_run is device
    rejected(lambda: Simulation._validate_solver_configuration([model("fb"), model("al", object())], options))

    # The rebuild entry itself must reject before discarding an existing device run.
    sim = simulation([model("fb")], SolverSettings(outer_atol=1e-3))
    device = sim.device_run
    rejected(sim._rebuild_solver)
    assert sim.device_run is device
    print("PASS solver configuration rejection preserves installed state")


if __name__ == "__main__":
    main()
