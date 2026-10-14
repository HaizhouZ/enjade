"""Rest quadrature and once-per-outer area partition for shell contacts."""

import numpy as np


def build_contact_areas(model):
    if len(model.data["tet_indices"]):
        raise ValueError(
            "Area-weighted contact currently supports shells and rigid bodies"
        )
    if model.contact.reference_area <= 0:
        raise ValueError("A positive fixed contact reference area is required")
    n = len(model.rest)
    soft = model.soft_vertex_count
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    area = np.zeros(n, dtype=np.float64)
    for tri, measure in zip(model.data["tri_indices"], model.data["tri_areas"]):
        if np.any(tri >= soft):
            raise ValueError("Shell triangle crosses rigid ownership")
        area[tri] += float(measure) / 3
        for i in tri[1:]:
            parent[find(int(i))] = find(int(tri[0]))
    roots = [find(i) for i in range(soft)]
    _, component = np.unique(roots, return_inverse=True)
    labels = np.empty(n, np.int32)
    labels[:soft] = component
    base = int(component.max() + 1) if soft else 0
    begin = soft
    for j, body in enumerate(model.bodies):
        labels[begin : begin + len(body.points)] = base + j
        begin += len(body.points)
    if soft and np.any(area[:soft] <= 0):
        raise ValueError("Area-weighted soft vertices must belong to a shell surface")
    area[:soft] /= model.contact.reference_area
    area[soft:] = 1  # rigid-plane and rigid-rigid retain their current law
    return area.astype(np.float32), labels


class ContactArea:
    def __init__(self, dual):
        import torch
        from vertex_lab.aot.kernel_api import make_contact_area
        from vertex_lab.common.fields import Field

        b = dual.batch
        w = b.worlds[0]
        s = b.contact_slots
        self.enabled = bool(s.layout[Field.contact_area_enabled])
        if not self.enabled:
            return
        self.weight = torch.ones((b.size, w.cap), device="cuda")
        b.storage["contact_slot_area_weight"] = self.weight
        for i, world in enumerate(b.worlds):
            world.contact_slot_area_weight = self.weight[i]
        self.kernel = make_contact_area(b.size, w.n, w.ni, w.nf, w.cap, s.layout)
        self.args = (
            b.args[0].view(b.size, w.ni),
            b.args[1].view(b.size, w.nf),
            dual.anchor,
            s.tensors["ids"],
            s.tensors["weights"],
            s.tensors["state"],
            s.tensors["rows"],
            b.storage["count"],
            b.contact_slots.response,
            self.weight,
            s.inputs,
            b.compact_local.values["ContactSources"],
            b.compact_local.values["ContactEnds"],
        )

    def apply(self):
        if self.enabled:
            import torch

            with torch.cuda.nvtx.range("stage/contact_refresh/area_partition"):
                self.kernel(*self.args)
