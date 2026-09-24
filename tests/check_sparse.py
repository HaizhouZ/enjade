"""Sparse apply must preserve untouched state and every truncated endpoint."""

from pathlib import Path
import sys, json
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from throughput import Work, compile_set, CONFIGS
from vertex_lab.kernels import make_kernel, SOURCE

rows = []
for f in [56, 110, 156]:
    w = Work(Path(f"data/native-probes/probe_{f}/sweep.npz"))
    o = np.load(f"data/native-probes/probe_{f}/dat-oracle.npz")
    configs = [CONFIGS["base"], CONFIGS["spread"]]
    ks = [compile_set(w.n, c, ["split"]) for c in configs]
    owned = make_kernel(w.n, 8, 24, 320, 8, SOURCE, False, 0, True)
    for case in range(3):
        for color in range(8):
            delta = o[f"d_{case}"].copy()
            q = w.a["reference"] + delta
            # Only the current color changes between consistent input and DAT.
            mask = w.a["particle_colors"] == color
            delta[mask] += np.array([1e-5, -2e-5, 3e-5], np.float32)
            out = []
            for kernels in ks:
                w.reset()
                w.args[2].copy_(torch.as_tensor(q, device="cuda"))
                w.args[3].copy_(torch.as_tensor(delta, device="cuda"))
                kernels[1](*w.args, color)
                kernels[2](*w.args, color)
                out.append(w.output())
            w.reset()
            w.args[2].copy_(torch.as_tensor(q, device="cuda"))
            w.args[3].copy_(torch.as_tensor(delta, device="cuda"))
            owned(*w.args, color)
            out.append(w.output())
            for candidate in out[1:]:
                for x, y in zip(out[0], candidate):
                    np.testing.assert_array_equal(x, y)
            rows.append(
                dict(
                    frame=f,
                    case=case,
                    color=color,
                    truncated=int((out[0][2] < 1).sum()),
                    exact=True,
                )
            )
Path("results/sparse-checks.json").write_text(json.dumps(rows, indent=2))
print(
    "PASS",
    len(rows),
    "sparse DAT/apply comparisons, truncated cases",
    sum(r["truncated"] > 0 for r in rows),
)
