"""Frame-initial DAT is run once per output frame, including multiworld."""

from vertex_lab.solver.runtime import Simulation


class Solver:
    def __init__(self):
        self.calls = []

    def advance(self, sweeps, initial_dat=True):
        self.calls.append((sweeps, initial_dat))


def main():
    simulation = Simulation.__new__(Simulation)
    simulation.batch_execution = "serial"
    simulation.runtime_batches = [object(), object()]
    simulation._solvers = [Solver(), Solver()]
    simulation.substeps = 5
    simulation.sweeps = 3
    simulation._advance()
    expected = [(3, True)] + [(3, False)] * 4
    assert all(solver.calls == expected for solver in simulation._solvers)
    simulation._advance()
    assert all(solver.calls == expected * 2 for solver in simulation._solvers)
    print("PASS frame-initial DAT once per frame and world")


if __name__ == "__main__":
    main()
