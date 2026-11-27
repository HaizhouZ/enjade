"""Evaluate both acceptance rules at every state on the recorded impact trajectory."""

import argparse
import json
from pathlib import Path
import numpy as np
import shared_scenes as sc


def run(out):
    out.mkdir(exist_ok=False, parents=True)
    model = sc.fr.Model.load(sc.SANDWICH)
    sim = sc.fr.Simulation(
        [model],
        dt=0.01,
        sweeps=20,
        gravity=(0, 0, -9.81),
        cache_capacity=16384,
        solver_options=sc.fr.SolverSettings(
            inner=10, linesearch=True, affine_bodies=True, dat_max_passes=8
        ),
    )
    solver = sim.solvers[0]
    dat = solver.dat
    native = dat._refine
    with sc.ExperimentRecord(
        out, [__file__, sc.SANDWICH, sc.BACKEND, sc.ASSEMBLY]
    ) as rec:
        rec.case("same-trial-native-and-shared", sim, sc.SANDWICH)

        class ImpactRows:
            calls = 0

            def check(self, matrix, bounds, caps, solution):
                self.calls += 1
                if self.calls != 12 * 21:
                    return
                # A row cannot constrain this vertex if its maximum over the
                # entire box of allowed factors is already within the budget.
                col = matrix[:, 117].toarray().ravel()
                can_bind = matrix.maximum(0) @ caps > bounds
                report = dict(
                    rows=len(bounds),
                    cap_117=float(caps[117]),
                    positive_rows=int((col > 0).sum()),
                    potentially_limiting_positive_rows=int(
                        ((col > 0) & can_bind).sum()
                    ),
                )
                (out / "point117.json").write_text(json.dumps(report, indent=2))

        lp = sc.bind_sandwich(sim, model, ImpactRows())
        shared = dat._refine
        trace = []

        def compare():
            # Native gather writes Previous and Next. Restore both before running shared.
            previous = dat.iteration.Previous.clone()
            initial = dat.iteration.Next.clone()
            native()
            old = dat.iteration.Next.numpy()[0]
            dat.iteration.Previous.copy_(previous)
            dat.iteration.Next.copy_(initial)
            shared()
            new = dat.iteration.Next.numpy()[0]
            ns = model.soft_vertex_count
            z = solver.integration.anchor.numpy()[0, :ns, 2]
            dz = solver.integration.displacement.numpy()[0, :ns, 2]
            trace.append((z, dz, old[:ns], new[:ns]))

        dat._refine = compare
        base = (
            sc.ROOT
            / "outputs/maximal-scalar-videos/motion-diagnosis/sandwich-control/record.npz"
        )
        reference = np.load(base)["q"]
        for frame in range(1, 15):
            sim.step()
            np.testing.assert_array_equal(sim.worlds[0].positions(), reference[frame])
        t = np.array(trace)
        original = np.load(base)["stages"].reshape(5, 21, 2, model.soft_vertex_count)
        np.testing.assert_array_equal(
            t.reshape(14, 21, 4, model.soft_vertex_count)[9:14, :, [1, 3], :], original
        )
        assert lp.simplex.stats.numpy()[3] == 14 * 21
        np.savez_compressed(
            out / "acceptance.npz",
            anchor_z=t[:, 0],
            dz=t[:, 1],
            native=t[:, 2],
            shared=t[:, 3],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
