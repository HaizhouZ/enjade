"""Independent material dictionaries and baseline storage metadata."""

from dataclasses import dataclass
import hashlib
import math
import numpy as np

from .world_pack_plan import PACK


MATERIALS = (("tri_materials", 3), ("edge_bending_properties", 2), ("tet_materials", 3))
GEOMETRY = (
    "tri_poses",
    "tri_areas",
    "edge_rest_length",
    "edge_rest_angle",
    "tet_poses",
)


@dataclass(frozen=True)
class StorageSpec:
    nt: int
    ne: int
    nz: int
    capacities: tuple
    id_dtype: str
    scales: tuple

    @property
    def ids(self):
        return self.nt + self.ne + self.nz

    @property
    def table(self):
        return self.capacities[0] * 3 + self.capacities[1] * 2 + self.capacities[2] * 3

    @property
    def geometry(self):
        return self.nt * 5 + self.ne * 2 + self.nz * 9

    @property
    def prior(self):
        return self.nt * 3 + self.ne + self.nz * 6

    def constants(self):
        return (
            self.nt,
            self.ne,
            self.nz,
            *self.capacities,
            self.id_dtype,
            *self.scales,
        )


def build_storage_plan(payloads, *, storage_pack=PACK):
    """Metadata only; geometry/prior conversion is performed on GPU.

    Rebuild on edits: this immutable plan contains no references to mutable source
    material arrays. IDs never refer to another world's coefficients.
    """
    if storage_pack <= 0:
        raise ValueError("Storage pack must be positive")
    if not payloads:
        raise ValueError("At least one world is required")
    counts = tuple(len(payloads[0][key]) for key, _ in MATERIALS)
    groups, capacities = [], [1, 1, 1]
    digest = hashlib.sha256()
    maxima = np.zeros(5, np.float64)
    for payload in payloads:
        if tuple(len(payload[key]) for key, _ in MATERIALS) != counts:
            raise ValueError("Storage group requires matching element counts")
        world = []
        for kind, (key, width) in enumerate(MATERIALS):
            values = np.ascontiguousarray(payload[key][:, :width], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {key}")
            digest.update(values.tobytes())
            bits, inverse = np.unique(
                values.view(np.uint32), axis=0, return_inverse=True
            )
            capacities[kind] = max(capacities[kind], len(bits))
            world.append((bits.view(np.float32), inverse))
        for kind, key in enumerate(GEOMETRY):
            values = np.asarray(payload[key], dtype=np.float32)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {key}")
            digest.update(values.tobytes())
            maxima[kind] = max(maxima[kind], float(np.abs(values).max(initial=0)))
        groups.append(world)
    limit = max(capacities)
    dtype = "uint8" if limit <= 256 else "uint16" if limit <= 65536 else "uint32"
    scales = tuple(
        2.0 ** min(127, max(-126, math.frexp(float(x))[1])) if x else 1.0
        for x in maxima
    )
    spec = StorageSpec(*counts, tuple(capacities), dtype, scales)
    packs = (len(payloads) + storage_pack - 1) // storage_pack
    ids = np.zeros((packs, max(1, spec.ids), storage_pack), dtype=dtype)
    table = np.zeros((packs, max(1, spec.table), storage_pack), np.float32)
    for w, world in enumerate(groups):
        ibase = tbase = 0
        for kind, ((_, width), (values, inverse)) in enumerate(zip(MATERIALS, world)):
            ids[w // storage_pack, ibase : ibase + counts[kind], w % storage_pack] = (
                inverse
            )
            table[w // storage_pack, tbase : tbase + values.size, w % storage_pack] = (
                values.ravel()
            )
            ibase += counts[kind]
            tbase += capacities[kind] * width
    return (
        spec,
        ids,
        table,
        dict(
            input_sha256=digest.hexdigest(),
            worlds=len(payloads),
            storage_pack=storage_pack,
            unique_materials_per_world=[[len(x[0]) for x in world] for world in groups],
            material_id_bytes=ids.nbytes,
            material_table_bytes=table.nbytes,
            scales=scales,
            capacities=capacities,
            id_dtype=dtype,
        ),
    )
