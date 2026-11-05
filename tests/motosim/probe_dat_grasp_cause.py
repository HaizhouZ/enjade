"""Read-only production DAT trace used by the clamp regression."""

# ruff: noqa: E402
import sys

sys.path[:0] = ["src", "tests/performance", "tests/body", "tests/motosim"]
import numpy as np
from probe_grasp_dat_stall import Observer

from vertex_lab.common import runtime as gpu


class Trace(Observer):
    def __init__(self, sim, bounds=False, responses=False):
        super().__init__(sim)
        slots = self.owner.batch.contact_slots.history._asdict()
        self.sources = {
            "body_before": self.owner.bodies.anchor,
            "body_trial": self.owner.bodies.trial,
            "body_after": self.owner.bodies.anchor,
            **{k: slots[k] for k in ("ids", "weights", "state", "rows", "control")},
        }
        self.extra = {
            k: gpu.empty((self.steps, *v.shape), dtype=v.dtype)
            for k, v in self.sources.items()
        }

        self.pre_sources = {}
        self.pre = {}
        if responses:
            self.pre_sources = {
                k: slots[k]
                for k in ("ids", "weights", "state", "data", "rows", "control", "keys")
            }
            self.pre_sources["inputs"] = self.owner.batch.contact_slots.inputs
            self.pre = {
                k: gpu.zeros((self.steps, *v.shape), dtype=v.dtype)
                for k, v in self.pre_sources.items()
            }
            original_refresh = self.owner.refresh

            def refresh(first):
                original_refresh(first)
                for k, v in self.pre_sources.items():
                    self.pre[k][self.cursor].copy_(v)

            self.owner.refresh = refresh
        self.bound_sources = {}
        if bounds:
            self.bound_sources = {
                k: self.accept.values[k]
                for k in ("F", "I", "Coefficients", "Active", "ActiveCount", "Count")
            }
        self.bound_buffers = {
            k: gpu.empty((self.steps, *v.shape), dtype=v.dtype)
            for k, v in self.bound_sources.items()
        }

    def advance(self, first=False, bound=False):
        i = 0 if first else self.cursor
        for k, v in self.sources.items():
            if k != "body_after":
                self.extra[k][i].copy_(v)
        super().advance(first, bound)
        self.extra["body_after"][i].copy_(self.sources["body_after"])
        for k, v in self.bound_sources.items():
            self.bound_buffers[k][i].copy_(v)

    def save_trace(self, frame, output):
        data = dict(self.host)
        if self.pre:
            pre = {k: v.numpy()[:, 0] for k, v in self.pre.items()}
            for i in range(1, self.steps):
                valid = pre["rows"][i, : pre["control"][i, 1]]
                for k in ("ids", "weights", "data", "keys"):
                    data[f"pre_{k}_{i}"] = pre[k][i][:, valid].T
                data[f"pre_state_{i}"] = pre["state"][i, valid]
                data[f"pre_inputs_{i}"] = pre["inputs"][i, valid]
                data[f"pre_slots_{i}"] = valid
        data.update({k: v.numpy()[:, 0] for k, v in self.bound_buffers.items()})
        for k in ("body_before", "body_trial", "body_after"):
            data[k] = self.extra[k].numpy()[:, 0]
        rows = self.extra["rows"].numpy()[:, 0]
        control = self.extra["control"].numpy()[:, 0]
        ids = self.extra["ids"].numpy()[:, 0]
        weights = self.extra["weights"].numpy()[:, 0]
        state = self.extra["state"].numpy()[:, 0]
        for i in range(self.steps):
            valid = rows[i, : control[i, 1]]
            data[f"contact_ids_{i}"] = ids[i][:, valid].T
            data[f"contact_weights_{i}"] = weights[i][:, valid].T
            data[f"contact_state_{i}"] = state[i, valid]
            data[f"contact_slots_{i}"] = valid
        np.savez_compressed(output / f"trace-{frame:04d}.npz", **data)
