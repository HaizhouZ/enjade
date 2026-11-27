"""Trace the physical forces on the two finger pads without changing solver inputs."""

import ctypes as C
import json

import numpy as np
from vertex_lab.common import runtime as gpu


class Probe(C.Structure):
    _fields_ = [
        (k, C.c_int)
        for k in "cap state_width input_width data_width soft vertices limit".split()
    ] + [
        (k, C.c_void_p)
        for k in "count out status rows owner ids state weights data input compliance trial pose dx basis material anchor anchorpose".split()
    ]


class LoadTrace:
    def __init__(self, solver, model, library):
        self.lib = C.CDLL(str(library))
        self.lib.probe_rows.restype = None
        self.lib.probe_rows.argtypes = [Probe, C.c_int, C.c_void_p]
        h = self.history = solver.contact.history
        a = solver.assembly.data
        b = solver.body_transition.data
        g = solver.integration
        self.owner = gpu.tensor(np.asarray(model.data.vertex_body, dtype=np.int32))
        self.count = gpu.zeros(6, dtype=gpu.int32)
        self.values = gpu.zeros((5, 256, 48))
        ts = [
            self.count,
            self.values,
            g.status,
            h.rows,
            self.owner,
            h.ids,
            h.state,
            h.weights,
            h.data,
            solver.contact.inputs,
            solver.contact.compliance,
            g.trial,
            b.trial,
            a.displacement,
            b.basis,
            b.points,
            g.anchor,
            b.anchor,
        ]
        assert all(t.is_contiguous() for t in ts)
        self.data = Probe(
            h.ids.shape[2],
            h.state.shape[2],
            solver.contact.inputs.shape[2],
            h.data.shape[1],
            a.soft,
            len(model.data.vertex_body),
            256,
            *[t.data_ptr() for t in ts],
        )
        self.slices = []
        self.counts = []
        self.audits = {}
        finish = solver.finish_outer

        def observe(phase):
            self.lib.probe_rows(self.data, phase, int(gpu.current_stream().cuda_stream))

        solver.contact_recovery.calls = (
            *solver.contact_recovery.calls,
            lambda: observe(1),
        )

        def traced():
            observe(0)
            finish()
            observe(2)

        solver.finish_outer = traced

    def collect(self, frame, device):
        counters = self.count.numpy()
        assert counters[5] == 5, counters
        counts = counters[:5]
        assert counts.max() <= 256 and counts.min() >= 0, counts
        values = self.values.numpy()
        self.counts.extend(counts)
        self.slices.extend(values[j, :n].copy() for j, n in enumerate(counts))
        if frame in {
            258,
            267,
            317,
            377,
            497,
            617,
            618,
            857,
            1097,
            1144,
            1199,
            1200,
            1457,
        }:
            h = self.history
            n = int(h.control.numpy()[0, 1])
            gathered = {}
            owners = self.owner.numpy()
            ids = h.ids.numpy()[0].T
            w = h.weights.numpy()[0].T
            s = h.state.numpy()[0]
            for name, t in [("rows", h.rows), ("previous", h.previous)]:
                slots = t.numpy()[0, :n]
                assert np.all((slots >= 0) & (slots < len(ids)))
                rowids = ids[slots]
                weights = w[slots].astype(float)
                valid = rowids >= 0
                own = owners[rowids.clip(min=0)]
                forces = s[slots, :3].astype(float)
                normals = s[slots, 4:7].astype(float)
                fn = np.maximum(0, np.sum(forces * normals, axis=1))
                for b in (8, 9):
                    mask = (
                        (valid & (own == b)).any(1)
                        & (valid & (own < 0)).any(1)
                        & ((weights != 0).sum(1) > 1)
                    )
                    bw = (weights * (valid & (own == b))).sum(1)
                    gathered[f"{name}{b}"] = dict(
                        load=float(fn[mask].sum()),
                        count=int((fn[mask] > 1e-6).sum()),
                        duplicate_slots=int(mask.sum() - len(np.unique(slots[mask]))),
                        force=(bw[mask, None] * fn[mask, None] * normals[mask])
                        .sum(0)
                        .tolist(),
                        contact_force=(bw[mask, None] * forces[mask]).sum(0).tolist(),
                        max_weight_error=float(
                            np.max(abs(abs(bw[mask]) - 1), initial=0)
                        ),
                    )
            r = device.records[0]
            for name, t in [
                ("loads", r.body_loads),
                ("forces", r.body_forces),
                ("contacts", r.body_contacts),
            ]:
                gathered[name] = t[frame].numpy()[8:10].tolist()
            self.audits[frame] = gathered

    def save(self, output):
        np.savez_compressed(
            output / "rows.npz", counts=self.counts, rows=np.concatenate(self.slices)
        )
        (output / "audit.json").write_text(json.dumps(self.audits, indent=2))
