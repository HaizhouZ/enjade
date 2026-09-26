"""Storage arithmetic for the proposed replacement; no numerical simulation."""

import json
from pathlib import Path
import re


metadata = json.loads(Path("results/storage-pack8-directw8-fp32.json").read_text())
nt, ne, nz, ct, ce, cz = metadata["spec"][:6]
check = json.loads(Path("results/direct8-storage-check.json").read_text())
tir = Path("results/storage-pack8-directw8-fp32.tir").read_text()
words = int(re.search(r"Descriptors_1 = T.decl_buffer\(\((\d+),", tir)[1])
qwords = int(re.search(r"AllD_1 = T.decl_buffer\(\((\d+),", tir)[1])
worlds = check["active_worlds"]
n = qwords // (3 * worlds)
assert words % 10 == 0 and worlds == 8 and n == 6603
old_numeric = 4 * (8 * nt + 3 * ne + 16 * nz) + nt + ne + nz + ne + 32 * (ct + ce + cz)
# Conservative byte per material record for original enable predicates.
new_numeric = 4 * (9 * nt + 4 * ne + 14 * nz + n) + nt + ne + nz
old_descriptors = words * 4
new_descriptors = words // 10 * 4 * 4
unchanged_topology = check["shared_topology_bytes"] - old_descriptors
old_total = old_numeric * worlds + old_descriptors + unchanged_topology
new_total = new_numeric * worlds + new_descriptors + unchanged_topology
result = dict(
    scope="Proposed local material-record plus shared-topology allocation, not measured cache occupancy or DRAM traffic. FP32, independent world values.",
    counts=dict(worlds=worlds, vertices=n, membrane=nt, bending=ne, tet=nz),
    per_world_material_bytes=dict(old=old_numeric, proposed=new_numeric),
    shared_descriptor_bytes=dict(old=old_descriptors, proposed=new_descriptors),
    unchanged_topology_bytes=unchanged_topology,
    replacement_subset_bytes=dict(old=old_total, proposed=new_total),
    replacement_subset_reduction_percent=100 * (1 - new_total / old_total),
    per_incidence_logical_float_bytes=dict(
        membrane=dict(old_parameters=52, proposed_parameters=36, neighbor_Q=24, old_total=76, proposed_total=60),
        bending=dict(old_parameters=20, proposed_parameters=16, neighbor_Q=36, old_total=56, proposed_total=52),
        tet=dict(old_parameters=84, proposed_parameters=56, neighbor_Q=36, old_total=120, proposed_total=92),
    ),
    descriptor="One32bit(e<<2)|corner plus at most3other vertex IDs replaces10words; negative sentinel and checked e<2^29. Currentvertex supplied by Jobs. Kind implicit in loop, record offsets affine in e.",
    limits=[
        "Numeric material records alone expand because old material dictionaries shared coefficients across elements; savings require removing the original10word descriptors as well.",
        "Includes oneFP32constant material diagonal per vertex and onebyte enable flag per material record. No per-incidence material-value replication.",
        "Logical reads count active damping paths and current neighbor positions; exclude IDs/topology, contact/inertia and compiler pruning/cache reuse.",
        "Other local arrays are unchanged and excluded. Invalid/padded elements and actual cache-line lifetimes can change the resident footprint.",
        "Raw inputs remain available to preparation, but local must not access them or redundant oldprepared buffers. No per-sweep repacking is assumed.",
        "Contact old-position replacement is excluded from numeric savings to avoid guessing contact reuse/arity.",
        "No implementation, GPU parity, register count or achieved performance prediction is supplied by this budget.",
    ],
)
Path("results/local-precompute-budget.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
