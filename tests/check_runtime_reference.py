"""Same-state contact geometry, stabilization and DAT coverage against native Newton."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import Simulation, device
from vertex_lab.packing import INT, FLOAT


def run(model_path, reference):
    model = Model.load(model_path)
    sim = Simulation([model], sweeps=1)
    w = sim.worlds[0]
    maxima = dict(weights=0.0, normals=0.0, c0=0.0)
    frames = 0
    with np.load(reference) as native:
        while f"frame{frames}_q" in native:
            p = f"frame{frames}_"
            w.args[2].copy_(device(native[p + "q"]))
            for name in ("old_q", "inertia"):
                start = w.header[FLOAT[name]]
                w.args[1][start : start + 3 * w.n].copy_(
                    device(native[p + name].ravel())
                )
            w.refresh()
            count = int(w.count[1].item())
            keys = list(map(tuple, w.keys.cpu().numpy()[:count]))
            expected = [
                (0 if k[2] == -1 else 1, int(k[0]), int(k[1]))
                for k in native[p + "keys"]
            ]
            assert len(keys) == len(set(keys)), "AL contact pairs must be unique"
            assert set(keys) == set(expected)
            order = [keys.index(k) for k in expected]
            start = w.header[INT["contact_ids"]]
            corners = (
                w.args[0][start : start + 4 * count]
                .cpu()
                .numpy()
                .reshape(count, 4)[order]
            )
            np.testing.assert_array_equal(corners, native[p + "corners"])
            for field, name, width, tolerance in [
                ("contact_weights", "weights", 4, 1e-6),
                ("contact_normals", "normals", 3, 1e-5),
                ("contact_params", "c0", 7, 1e-7),
            ]:
                start = w.header[FLOAT[field]]
                actual = (
                    w.args[1][start : start + width * count]
                    .cpu()
                    .numpy()
                    .reshape(count, width)[order]
                )
                if name == "c0":
                    actual = actual[:, 3]
                target = native[p + name]
                np.testing.assert_allclose(actual, target, atol=tolerance, rtol=0)
                maxima[name] = max(
                    maxima[name], float(abs(actual - target).max(initial=0))
                )
            expected_dat = set()
            for kind, left, right in expected:
                if kind == 0:
                    expected_dat.add(
                        (0, left, *map(int, model.data["tri_indices"][right]))
                    )
                else:
                    a = tuple(map(int, model.data["edge_indices"][left, 2:]))
                    b = tuple(map(int, model.data["edge_indices"][right, 2:]))
                    expected_dat.add((1, *a, *b))
                    expected_dat.add((1, *b, *a))
            count = int(w.count[0].item())
            start = w.header[INT["dat_candidates"]]
            actual_dat = set(
                map(
                    tuple,
                    w.args[0][start : start + 5 * count]
                    .cpu()
                    .numpy()
                    .reshape(count, 5),
                )
            )
            assert actual_dat == expected_dat
            frames += 1
    assert frames > 0, "Reference contains no first-sweep states"
    return dict(
        frames=frames,
        max_absolute_errors=maxima,
        directed_DAT_candidates=True,
        scope="Same native first-sweep positions and physical prior positions; exact primitive identity, geometry and c0 comparison. Not dynamic trajectory equality.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = run(args.model, args.reference)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
