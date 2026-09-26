"""Separate source payload budgets from static liveness and allocated GPRs."""

import hashlib
import json
from pathlib import Path
import re


check = json.loads(Path("results/direct8-storage-check.json").read_text())
binary = Path("results/storage-pack8-directw8-fp32.cubin")
assert hashlib.sha256(binary.read_bytes()).hexdigest() == check["resources"]["pack8"]["cubin_sha256"]
live = Path("results/direct8-storage-live.txt").read_text()
assert int(re.search(r"SHI_REGISTERS=(\d+)", live)[1]) == 103
rows = [dict(pc=hex(int(m[1], 16)), instruction=m[2].strip(), live_gpr=int(m[3]))
        for m in re.finditer(r"/\*([0-9a-f]+)\*/(.*?)// \|\s*(\d+)\s*\|", live)]
peak = max(rows, key=lambda row: row["live_gpr"])
assert peak["pc"] == "0x4640" and peak["live_gpr"] == 94
payload = {}
for kind, fields in (
    ("membrane", dict(neighbor_Q=6, material_prepared=5, geometry=5, prior=3)),
    ("bending", dict(neighbor_Q=9, material_prepared=2, geometry=2, prior=1)),
    ("tet", dict(neighbor_Q=9, material_prepared=5, geometry=9, volume=1, prior=6)),
):
    payload[kind] = dict(float_fields=fields, float32_bytes=4 * sum(fields.values()),
                         additional_valid_bytes=1 if kind == "bending" else 0)
result = dict(
    binary_sha256=check["resources"]["pack8"]["cubin_sha256"],
    accumulator=dict(force_floats=3, hessian_floats=9, FP32_bytes=48),
    source_enabled_incidence_input_payload=payload,
    allocated_gpr_per_thread=103, static_liveness_peak=peak,
    selected_liveness=[row for row in rows if row["pc"] in ("0xc40", "0x22b0", "0x28f0", "0x3df0", "0x4640")],
    ordering="Serial incidence loop already accumulates one incidence at a time. Within an incidence, input record/coordinates are gathered before constitutive evaluation; tet prior and geometry survive into neighbor-Q gather. Next incidence starts after accumulation.",
    limits=[
        "Payload is enabled source-level field budget with active damping, excluding topology/IDs, timestep, center Q already loaded, contact/inertia, compiler pruning and cache transactions. It is not DRAM traffic or simultaneous GPR demand.",
        "nvdisasm liveness is static dataflow analysis, not measured dynamic occupancy.94live vs103allocated is not an identified9register saving.",
        "Temporary source arrays may alias/coalesce in machine code; acc/next/ff declarations must not be summed as independent full live matrices.",
        "Register GPRs include address/control values and arithmetic temporaries, not just loaded FP inputs. Peak0x4640is in tet coordinate gather.",
        "Changing input-consumption order may trade live ranges for stalls/reloads; no optimization or performance result is claimed.",
    ],
)
Path("results/direct8-live-analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
