"""Actual TileLang GPU color comparisons with prepared native inputs."""

import argparse
import os
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.model import Model
from vertex_lab.packing import FLOAT, INT, incidence
from vertex_lab.runtime import Simulation, device


def load_fixture(sim, p):
    # Host work here only indexes/uploads fixtures; both numerical paths run GPU.
    fixtures = p if isinstance(p, list) else [p] * len(sim.worlds)
    for w, p in zip(sim.worlds, fixtures):
        i, f, q, d, factors, lam, ks = w.args
        order, inverse = w.storage_order, w.public_order
        q.copy_(device(p["reference"][order]))
        d.zero_()
        factors.fill_(1)
        for key in ("reference", "old_q", "inertia"):
            start = w.header[FLOAT[key]]
            f[start : start + 3 * w.n].copy_(device(p[key][order].ravel()))
        contacts = p["contact_ids"]
        ids = np.where(contacts >= 0, inverse[np.maximum(contacts, 0)], -1)
        offsets, incidences = incidence(ids, w.n)
        candidates = p["dat_candidates"].copy()
        candidates[:, 1:] = inverse[candidates[:, 1:]]
        vertices = np.unique(candidates[:, 1:])
        mask = np.zeros(w.n, np.int32)
        mask[vertices] = 1
        for key, value in (
            ("contact_ids", ids),
            ("contact_offsets", offsets),
            ("contact_inc", incidences),
            ("dat_candidates", candidates),
            ("dat_vertices", vertices),
            ("dat_mask", mask),
        ):
            start = int(w.header[INT[key]])
            i[start : start + value.size].copy_(
                device(value.ravel(), dtype=torch.int32)
            )
        i[2], i[3], i[24] = len(candidates), len(ids), len(vertices)
        for key in (
            "contact_weights",
            "contact_normals",
            "contact_params",
            "contact_slip_offset",
        ):
            start = int(w.header[FLOAT[key]])
            f[start : start + p[key].size].copy_(device(p[key].ravel()))
        lam[: len(ids)].copy_(device(p["contact_lam"]))
        ks[: len(ids)].copy_(device(p["contact_params"][:, 0]))
    for batch in sim.runtime_batches:
        batch.prepare_material()
    for _, args, stages, _ in sim.groups:
        if "local_prepare" in stages:
            stages["local_prepare"](*args)
        if "sweep_prepare" in stages:
            stages["sweep_prepare"](*args)


def run(frame, worlds, ordered, pipeline, case="native"):
    model = Model.load("data/original-grasp-v3/model.npz")
    p = dict(np.load(f"data/native-probes/probe_{frame}/sweep.npz"))
    if case == "dense_contacts":
        for key in (
            "contact_ids",
            "contact_weights",
            "contact_normals",
            "contact_params",
            "contact_slip_offset",
            "contact_lam",
        ):
            p[key] = np.repeat(p[key], 4, axis=0)
        assert len(p["contact_ids"]) <= model.contact.capacity
    elif case == "no_dat":
        p["dat_candidates"] = p["dat_candidates"][:0]
    elif case == "disjoint":
        # Construct independent real candidate rows; no numerical host solver.
        used, rows = set(), []
        for row in p["dat_candidates"]:
            vertices = set(row[1:])
            if not used.intersection(vertices):
                rows.append(row)
                used.update(vertices)
        p["dat_candidates"] = np.array(rows, np.int32).reshape(-1, 5)
    elif case == "dense":
        p["dat_candidates"] = np.resize(
            p["dat_candidates"], (model.contact.capacity, 5)
        )
    elif case == "large_component":
        starts = np.arange(0, len(model.rest) - 3, 3, dtype=np.int32)
        starts = np.unique(np.append(starts, len(model.rest) - 4))
        p["dat_candidates"] = np.column_stack(
            (np.zeros(len(starts), np.int32), starts[:, None] + np.arange(4))
        ).astype(np.int32)
    elif case == "worlds":
        p = [
            dict(np.load(f"data/native-probes/probe_{(56, 110, 156)[j % 3]}/sweep.npz"))
            for j in range(worlds)
        ]
    dt = float(p[0]["dt"] if isinstance(p, list) else p["dt"])
    baseline = Simulation([model.clone() for _ in range(worlds)], dt=dt, sweeps=1)
    candidate = Simulation(
        [model.clone() for _ in range(worlds)],
        dt=dt,
        sweeps=1,
        pipeline=pipeline,
        vertex_order="color_spatial" if ordered else "original",
    )
    load_fixture(baseline, p)
    load_fixture(candidate, p)
    public = [device(w.public_order, dtype=torch.int64) for w in candidate.worlds]
    rows = []
    if os.environ.get("VERTEX_GPU_GUARD"):
        print("VERTEX_GPU_EXECUTION_BEGIN", flush=True)
    for color in range(8):
        for sim in (baseline, candidate):
            for _, args, stages, _ in sim.groups:
                if "sweep" in stages:
                    stages["sweep"].color(*args, color=color)
                else:
                    for name in ("local", "dat", "apply"):
                        stages[name](*args, color)
        row = dict(color=color)
        for key, index, tolerance in (
            ("q", 2, 1e-7),
            ("d", 3, 1e-7),
            ("factor", 4, 2e-5),
        ):
            error = max(
                float((a.args[index] - b.args[index][order]).abs().max().item())
                for a, b, order in zip(baseline.worlds, candidate.worlds, public)
            )
            row[key] = error
            assert error <= tolerance, (
                frame,
                worlds,
                ordered,
                pipeline,
                color,
                key,
                error,
            )
        rows.append(row)
    if os.environ.get("VERTEX_GPU_GUARD"):
        print("VERTEX_GPU_EXECUTION_END", flush=True)
    result = dict(
        frame=frame,
        worlds=worlds,
        ordered=ordered,
        pipeline=pipeline,
        case=case,
        colors=rows,
    )
    if pipeline == "inplace":
        owner = candidate.groups[0][2]["sweep"]
        result["gpu_component_counts"] = owner.roots[:, 0].cpu().tolist()
        result["allocated_bytes"] = owner.bytes
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=[
            "native",
            "no_dat",
            "disjoint",
            "dense",
            "dense_contacts",
            "worlds",
            "large_component",
        ],
        default="native",
    )
    parser.add_argument("--frames", nargs="+", type=int, default=[56, 110, 156])
    parser.add_argument("--worlds", type=int, default=2)
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument(
        "--pipeline",
        choices=[
            "split",
            "inplace",
            "inplace_split",
            "incidence",
            "element_access",
            "local_staged",
            "components",
            "components_prefetch",
        ],
        default="inplace",
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/inplace-gpu-check.json")
    )
    a = parser.parse_args()
    results = []
    for frame in a.frames:
        row = run(frame, a.worlds, a.ordered, a.pipeline, a.case)
        results.append(row)
        a.output.parent.mkdir(exist_ok=True, parents=True)
        a.output.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(row), flush=True)
