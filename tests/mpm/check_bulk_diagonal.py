"""Compare MPM's contact-free diagonal with the assembled bulk operator."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
from vertex_lab.model.particles import MPMAlgo, MPMLiquid, MPMSettings
from vertex_lab.model.scene import Model
from vertex_lab.model.materials import ShellMaterial
from vertex_lab.solver.runtime import Simulation


def check(with_fem):
    cfg = MPMSettings(nodes=8, spacing=.1, gravity=(0,0,0), sweeps=2, boundary=1)
    mpm = MPMAlgo([[.35,.35,.35], [.38,.35,.35]], [.001,.001],
                  material=MPMLiquid(), settings=cfg)
    if with_fem:
        shell = ShellMaterial(young=1000, poisson=.3, thickness=.001, density=1000)
        model = shell.create_model([[.2,.2,.2], [.3,.2,.2], [.2,.3,.2]],
                                   [[0,1,2]], pinned_vertices=[0])
        model.add_mpm(mpm)
    else:
        model = Model.mesh([], mpm=mpm)
    sim = Simulation([model], dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps)
    sim.step()
    assembly = sim.solvers[0].assembly
    data = assembly.data
    active = int(assembly.grid.layout.numpy()[1])
    rows, metadata = data.rows.numpy(), data.metadata.numpy()
    coeff, diag = data.coefficients.numpy(), data.bulk_diagonal.numpy()[0]
    expected = []
    for row in range(active):
        matches = [i for i in range(rows[4*row], rows[4*row+1]) if metadata[i,0] == row]
        assert len(matches) == 1
        ref = int(metadata[matches[0],1])
        block = coeff[ref >> 2:(ref >> 2)+9].reshape(3,3)
        expected.extend(np.diag(block))
    actual = diag[:3*active]
    movable = actual > 0
    np.testing.assert_allclose(actual[movable], np.asarray(expected)[movable], rtol=2e-5, atol=1e-5)
    assert active > 0 and np.all(np.isfinite(actual))
    if with_fem:
        grid = int(assembly.grid.layout.numpy()[0])
        assert active == grid + 3 and np.all(actual[3*grid:3*grid+3] == 0)
        assert np.all(actual[3*(grid+1):3*active] > 0)
    print(f"PASS contact-free compact diagonal ({active} nodes, FEM={with_fem})")


def main():
    check(False)
    check(True)

if __name__ == "__main__": main()
