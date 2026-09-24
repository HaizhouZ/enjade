"""Dense/sparse per-color equivalence, including dense and empty DAT memberships."""

import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from throughput import Work
from vertex_lab.packing import INT
from vertex_lab.tile_worlds import make_world_stage

rows = []
for frame in (56, 110, 156):
    w = Work(Path(f"data/native-probes/probe_{frame}/sweep.npz"))
    for membership in ("native", "all", "empty") if frame == 110 else ("native",):
        args = [x.unsqueeze(0).clone() for x in w.args]
        if membership != "native":
            header = args[0][0]
            start = int(header[INT["dat_vertices"]])
            mask = int(header[INT["dat_mask"]])
            if membership == "all":
                header[24] = w.n
                header[start : start + w.n] = torch.arange(
                    w.n - 1, -1, -1, device="cuda"
                )
                header[mask : mask + w.n] = 1
            else:
                header[24] = 0
                header[2] = 0
                header[mask : mask + w.n] = 0
        dense = [x.clone() for x in args]
        ni, nf, nk = args[0].shape[1], args[1].shape[1], args[5].shape[1]
        ks = {}
        for sparse in (False, True):
            ks[sparse] = {
                name: make_world_stage(
                    1,
                    w.n,
                    ni,
                    nf,
                    nk,
                    len(w.a["dat_candidates"]),
                    name,
                    sparse=sparse,
                    color_capacity=960,
                )
                for name in ("local", "dat", "apply")
            }
        errors = []
        for color in range(w.nc):
            for sparse, data in ((False, dense), (True, args)):
                for name in ("local", "dat", "apply"):
                    ks[sparse][name](*data, color)
            for index in (2, 3, 4):
                error = float((args[index] - dense[index]).abs().max())
                assert error == 0, (frame, membership, color, index, error)
                errors.append(error)
        rows.append(
            dict(
                frame=frame,
                membership=membership,
                colors=w.nc,
                max_Q_D_factor_error=max(errors),
            )
        )
print(json.dumps(rows, indent=2))
Path("results/runtime-sparse-check.json").write_text(json.dumps(rows, indent=2) + "\n")
