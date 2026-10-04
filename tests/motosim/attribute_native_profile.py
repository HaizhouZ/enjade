"""Attribute native frame kernels to their deepest CPU launch NVTX range."""

import collections
import argparse
import json
from pathlib import Path
import sqlite3

ap = argparse.ArgumentParser(__doc__)
ap.add_argument("--sqlite", default="results/trial-acceptance-profile.sqlite")
ap.add_argument("--range", dest="label", default="profile/native_uncaptured")
ap.add_argument(
    "--output", type=Path, default=Path("results/trial-acceptance-native-stages.json")
)
args = ap.parse_args()
c = sqlite3.connect(args.sqlite)
nv = c.execute(
    "select coalesce(n.text,s.value),n.start,n.end from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end is not null"
).fetchall()
a, b = next((a, b) for n, a, b in nv if n == args.label)
ranges = [(n, s, e) for n, s, e in nv if a <= s and e <= b]
ks = c.execute(
    "select k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,r.start,r.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join CUPTI_ACTIVITY_KIND_RUNTIME r on k.correlationId=r.correlationId join StringIds s on k.demangledName=s.id where k.start>=? and k.end<=?",
    (a, b),
).fetchall()
group = collections.defaultdict(lambda: [0, 0.0])
for s, e, gx, gy, gz, bx, by, bz, rs, re, name in ks:
    labels = [(ne - ns, n) for n, ns, ne in ranges if ns <= rs and re <= ne]
    label = min(labels)[1] if labels else "unlabeled"
    key = (label, gx, gy, gz, bx, by, bz, name)
    group[key][0] += 1
    group[key][1] += (e - s) / 1e6
rows = [
    dict(stage=k[0], grid=k[1:4], block=k[4:7], kernel=k[7], calls=v[0], gpu_ms=v[1])
    for k, v in sorted(group.items(), key=lambda x: -x[1][1])
]
args.output.write_text(
    json.dumps(dict(wall_ms=(b - a) / 1e6, rows=rows), indent=2) + "\n"
)
