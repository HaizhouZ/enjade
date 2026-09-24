"""Native per-color inputs, exact ownership schedule, changing GPU membership."""

import sys, json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from throughput import Work, CONFIGS, compile_set

rows = []
for f in [56, 110, 156]:
    w = Work(Path(f"data/native-probes/probe_{f}/sweep.npz"))
    baseline = compile_set(w.n, CONFIGS["base"], ["split"])
    candidate = compile_set(
        w.n, CONFIGS["striped320"], ["owned_split", "owned_refresh"]
    )
    for c in range(w.nc):
        out = []
        for k in [baseline, candidate]:
            w.reset()
            w.args[2].copy_(torch.as_tensor(w.a["trace_q"][c], device="cuda"))
            if c:
                w.args[3].copy_(
                    torch.as_tensor(w.a["trace_dout"][c - 1], device="cuda")
                )
            k[0](*w.args, c)
            np.testing.assert_allclose(
                w.args[3].cpu().numpy(), w.a["trace_dstar"][c], atol=1e-7, rtol=0
            )
            if k is baseline:
                k[1](*w.args, c)
                k[2](*w.args, c)
            else:
                k[8](*w.args, c)
            out.append(w.output())
        for x, y in zip(*out):
            np.testing.assert_array_equal(x, y)
        rows.append(dict(frame=f, color=c, exact=True))
    count = len(w.a["dat_candidates"])
    for size in [count, 0, 1, count // 2, count]:
        w.args[0][2] = size
        candidate[9](w.args[0])
        ip = w.args[0].cpu().numpy()
        expected = np.unique(w.a["dat_candidates"][:size, 1:])
        actual = np.sort(ip[ip[23] : ip[23] + ip[24]])
        np.testing.assert_array_equal(actual, expected)
        mask = np.zeros(w.n, np.int32)
        mask[expected] = 1
        np.testing.assert_array_equal(ip[ip[25] : ip[25] + w.n], mask)
    rows.append(
        dict(
            frame=f,
            membership_sizes_tested=[count, 0, 1, count // 2, count],
            exact=True,
        )
    )
Path("results/schedule-checks.json").write_text(json.dumps(rows, indent=2))
print("PASS 24 native color comparisons and 15 changing-membership checks")
