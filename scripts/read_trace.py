"""Summarize ordered split solver kernels from an Nsight Systems SQLite export."""

import argparse, json, sqlite3
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(__doc__)
p.add_argument("input", type=Path)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
db = sqlite3.connect(a.input)
rows = db.execute(
    "SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start"
).fetchall()
rows = [r for r in rows if r[2] == "main_kernel"]
assert len(rows) % 25 == 0, (len(rows), rows[:3])
n = len(rows) // 25
v = np.array([(end - start) / 1000 for start, end, _ in rows]).reshape(n, 25)
groups = {
    "local": list(range(0, 24, 3)),
    "DAT": list(range(1, 24, 3)),
    "apply": list(range(2, 24, 3)),
    "dual": [24],
}
summary = {
    name: dict(
        sum_per_sweep_p50_us=float(np.median(v[:, ids].sum(axis=1))),
        mean_kernel_us=float(v[:, ids].mean()),
    )
    for name, ids in groups.items()
}
out = dict(
    scope="Nsight Systems instrumented split Graph; kernel durations exclude between-kernel gaps",
    sweeps=n,
    stages=summary,
    all_kernel_sum_p50_us=float(np.median(v.sum(axis=1))),
)
a.output.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
