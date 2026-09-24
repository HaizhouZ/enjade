"""Compare new collision preparation with three original native grasp snapshots."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.runtime import World, device
from vertex_lab.packing import INT, FLOAT

model = Model.load("data/original-grasp-v3/model.npz")
rows = []
for frame in (56, 110, 156):
    with np.load(f"data/native-probes/probe_{frame}/sweep.npz") as a:
        w = World(model, positions=a["reference"])
        for field in ("old_q", "inertia"):
            start = w.header[FLOAT[field]]
            w.args[1][start : start + 3 * w.n].copy_(device(a[field].ravel()))
        w.refresh(first=True)
        count = int(w.count[0])
        start = w.header[INT["dat_candidates"]]
        actual = set(
            map(
                tuple, w.args[0][start : start + 5 * count].cpu().numpy().reshape(-1, 5)
            )
        )
        expected = set(map(tuple, a["dat_candidates"]))
        row = dict(
            frame=frame,
            native_candidates=len(expected),
            tile_candidates=len(actual),
            missing=len(expected - actual),
            extra=len(actual - expected),
        )
        print(json.dumps(row), flush=True)
        assert actual == expected, (
            list(expected - actual)[:5],
            list(actual - expected)[:5],
        )
        count = int(w.count[1])
        start = w.header[INT["contact_ids"]]
        actual_ids = list(
            map(
                tuple, w.args[0][start : start + 4 * count].cpu().numpy().reshape(-1, 4)
            )
        )
        native_ids = list(map(tuple, a["contact_ids"]))
        assert set(actual_ids) == set(native_ids)
        order = [actual_ids.index(k) for k in native_ids]
        for field, width, tolerance in (
            ("contact_weights", 4, 1e-6),
            ("contact_normals", 3, 1e-5),
            ("contact_params", 7, 1e-6),
        ):
            start = w.header[FLOAT[field]]
            values = (
                w.args[1][start : start + width * count]
                .cpu()
                .numpy()
                .reshape(-1, width)[order]
            )
            native = a[field]
            if field == "contact_params":
                values, native = values[:, 1:], native[:, 1:]
            error = float(abs(values - native).max(initial=0))
            row[field + "_max_error"] = error
            if field == "contact_normals":
                # Normalization amplifies position roundoff inversely with separation.
                ids = a["contact_ids"]
                positions = a["reference"][np.maximum(ids, 0)].astype(np.float64)
                delta = (positions * a["contact_weights"][:, :, None]).sum(1)
                distance = np.linalg.norm(delta, axis=1)
                bound = (
                    32
                    * np.finfo(np.float32).eps
                    * np.max(abs(positions), axis=(1, 2))
                    / np.maximum(distance, 1e-12)
                )
                plane = (ids < 0).any(1)
                bound[plane] = 1e-6
                normal_error = np.linalg.norm(values - native, axis=1)
                assert np.all(normal_error <= bound), (normal_error.max(), bound.max())
                row["normal_roundoff_bound_max_ratio"] = float(
                    (normal_error / np.maximum(bound, 1e-30)).max()
                )
            else:
                np.testing.assert_allclose(values, native, atol=tolerance, rtol=1e-5)
        rows.append(row)
Path("results/grasp-contact-check.json").write_text(json.dumps(rows, indent=2) + "\n")
