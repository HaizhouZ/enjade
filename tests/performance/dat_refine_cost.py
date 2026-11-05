"""Same-state DAT cost, including indexing and factor publication.

Profile with Nsight Systems --trace=cuda,nvtx --cuda-graph-trace=node.
All host decoding is offline; each measured replay is a native device graph.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from vertex_lab.aot.dispatch import kernel
from vertex_lab.common import runtime as gpu
from vertex_lab.common.launch import arguments_for
from vertex_lab.contact.dat_refine import Refinement


def bind(operation, values, *choices):
    program = kernel(operation, *choices)
    return partial(program, *arguments_for(program, values))


def refinement(values, passes):
    calls = Refinement.bind(values, passes)

    def call():
        for program in calls:
            program()

    return call


def run(path, repeats):
    with np.load(path) as z:
        n = int(z["vertices"])
        caps = z["Caps"]
        worlds, extent = caps.shape
        capacity = z["Coefficients"].shape[1]
        arrays = {
            k: z[k]
            for k in ("F", "Coefficients", "Active", "ActiveCount", "Caps", "Count")
        }
        arrays.update(
            BodyPose=np.zeros((worlds, max(1, extent - n), 7), np.float32),
            BodyMotion=np.zeros((worlds, max(1, extent - n), 6), np.float32),
            I=z["Header"],
            Previous=np.zeros_like(caps),
            Next=caps.copy(),
            Factors=np.zeros((worlds, n), np.float32),
            BodyFactors=np.zeros((worlds, max(1, extent - n)), np.float32),
            D=np.zeros((worlds, n, 3), np.float32),
            Curve=np.zeros((worlds, 1, 5), np.float32),
            Geometry=np.zeros((worlds, capacity, 10), np.float32),
            Table=np.zeros((worlds, 1, 22), np.float32),
        )
        frame = (
            int(z["frame"]) if "frame" in z else int(path.stem.removeprefix("frame"))
        )
    values = {}
    for name, array in arrays.items():
        value = gpu.empty(array.shape, dtype=str(array.dtype))
        value.copy_(array)
        values[name] = value
    values.update(
        AllI=values["I"],
        AllF=values["F"],
        Status=values["Count"],
        Passes=2,
        jobs=128,
        planes=0,
    )
    workspace = Refinement.allocate(worlds, extent, capacity, "cuda")
    values.update(workspace.named_values())
    from tests.motosim.check_dat_refine import oracle

    values["Next"].copy_(oracle(values, 1))
    first = values["Next"].clone()
    publish = bind("contact.dat_accept.vectors_program", values, "publish", False)
    records = []
    for passes in (1, 2, 8, 32):
        refine = refinement(values, passes)

        def call():
            values["Next"].copy_(first)
            refine()
            publish()

        call()
        output = values["Next"].numpy()
        graph = gpu.Graph()
        with graph.capture():
            call()
        for _ in range(20):
            graph.replay()
        gpu.synchronize()
        label = f"refine_cost/f{frame}/refine/{passes}"
        with gpu.trace(label):
            for _ in range(repeats):
                graph.replay()
            gpu.synchronize()
        records.append(
            dict(
                label=label,
                repeats=repeats,
                active=int(arrays["ActiveCount"][0]),
                acceptance_sum=float(output.sum()),
            )
        )
    return records


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("snapshots", type=Path, nargs="+")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--output", type=Path, default=Path("build/dat-refine-cost.json"))
    args = ap.parse_args()
    results = [row for p in args.snapshots for row in run(p, args.repeats)]
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
