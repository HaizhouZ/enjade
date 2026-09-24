"""DAT factors compared to original functions, including active truncation."""

from pathlib import Path
import sys, json
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack
from vertex_lab.kernels import compile_kernels

root = Path(sys.argv[1])
reports = []
for folder in sorted(root.glob("probe_*")):
    a = dict(np.load(folder / "sweep.npz"))
    oracle = np.load(folder / "dat-oracle.npz")
    ip, fp = pack(a)
    to = lambda v: torch.as_tensor(v, device="cuda")
    I, F = to(ip), to(fp)
    q = to(a["reference"])
    d = torch.zeros_like(q)
    ts = torch.ones(len(q), device="cuda")
    lam = to(a["contact_lam"])
    ks = to(a["contact_params"][:, 0].copy())
    kernel = compile_kernels(len(q))[1]
    for j in range(3):
        d.copy_(to(oracle[f"d_{j}"]))
        ts.fill_(1)
        kernel(I, F, q, d, ts, lam, ks, 0)
        actual = ts.cpu().numpy()
        wanted = oracle[f"t_{j}"]
        err = float(abs(actual - wanted).max())
        np.testing.assert_allclose(actual, wanted, rtol=0, atol=5e-6)
        assert np.array_equal(actual < 1, wanted < 1)
        reports.append(
            dict(
                probe=folder.name,
                case=j,
                truncated=int(np.sum(wanted < 1)),
                max_factor_error=err,
            )
        )
print(json.dumps(reports, indent=2))
Path("results/dat-checks.json").write_text(json.dumps(reports, indent=2))
