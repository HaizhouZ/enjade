"""Compare identical complete grasp-frame replays, including keyed contacts."""

# ruff: noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests/grasp")]
from grasp_input import load_input
from state_snapshot import snapshot, restore
from vertex_lab.solver.runtime import Simulation
from vertex_lab.common.fields import Field
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=43)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--solver", choices=("pcg", "vbd"), default="pcg")
    parser.add_argument("--outer", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model, motion, _ = load_input()
    sim = Simulation(
        [model.clone() for _ in range(args.worlds)],
        dt=1 / 120,
        sweeps=args.outer,
        cache_capacity=1048576,
    )
    if args.solver == "pcg":
        install_dual_state_local_pcg(sim, 5, residual_forwarding=args.rf)
    sim.enable_graph()
    graph = sim.graph
    w, b = sim.worlds[0], sim.runtime_batches[0]
    owner = b.nonlocal_step

    def target(frame):
        q = model.rest.copy()
        for side in (1, 2):
            q[motion["group"] == side] += (
                motion["targets"][frame, side - 1] - motion["targets"][0, side - 1]
            )
        for world in sim.worlds:
            world.set_targets(q)

    for frame in range(1, args.frame):
        target(frame)
        sim.step()
    target(args.frame)
    saved, entry_time = snapshot(sim), sim.time
    all_rows, arrays = [], {}

    def collect(stage, run, index):
        s = b.contact_slots.tensors
        count = (
            int(b.args[0].view(1, -1)[0, Field.contact_count].item())
            if stage in ("refresh", "trial_step")
            else int(s["control"][0, 1].item())
        )
        slots = s["rows"][0, :count].long()
        keys = s["keys"][0, :, slots].T.cpu().numpy()
        order = np.lexsort(keys.T[::-1]) if len(keys) else np.empty(0, dtype=int)
        data = dict(
            anchor=(owner.anchor if args.solver == "pcg" else b.args[2])
            .cpu()
            .numpy()
            .copy(),
            velocity=b.velocity.cpu().numpy().copy(),
            keys=keys[order],
        )
        if args.solver == "pcg":
            data["trial"] = owner.trial.cpu().numpy().copy()
        if stage == "final":
            for wi, world in enumerate(sim.worlds):
                for field, value in world.contact_snapshot().items():
                    data[f"export_w{wi}_{field}"] = value
        for field in ("weights", "data", "state"):
            data[field] = s[field][0, :, slots].T.cpu().numpy()[order]
        for wi in range(1, b.size):
            current_count = (
                int(b.args[0].view(b.size, -1)[wi, Field.contact_count].item())
                if stage in ("refresh", "trial_step")
                else int(s["control"][wi, 1].item())
            )
            current_slots = s["rows"][wi, :current_count].long()
            current_keys = s["keys"][wi, :, current_slots].T.cpu().numpy()
            current_order = (
                np.lexsort(current_keys.T[::-1])
                if len(current_keys)
                else np.empty(0, dtype=int)
            )
            data[f"keys_w{wi}"] = current_keys[current_order]
            for field in ("weights", "data", "state"):
                data[f"{field}_w{wi}"] = (
                    s[field][wi, :, current_slots].T.cpu().numpy()[current_order]
                )
        if stage == "refresh":
            local = b.compact_local
            ints = b.args[0].view(1, -1)
            start = local.layout[Field.contact_offsets]
            end = int(ints[0, start + w.n].item())
            start = local.layout[Field.contact_inc]
            inc = ints[0, start : start + end].long()
            identity = s["keys"][0, :, inc // 4].T
            data["incidence_order"] = (
                torch.cat((identity, (inc % 4)[:, None]), dim=1).cpu().numpy()
            )
        row = dict(
            run=run,
            stage=stage,
            index=index,
            contacts=count,
            duplicate_keys=count - len(np.unique(keys, axis=0)),
        )
        for name, value in data.items():
            row[name] = hashlib.sha256(value.tobytes()).hexdigest()
        arrays[run, index] = data
        all_rows.append(row)

    modes = ("graph", "eager") if args.solver == "pcg" else ("graph",)
    for mode in modes:
        for repeat in range(args.repeats):
            run = f"{mode}-{repeat}"
            restore(sim, saved)
            sim.time = entry_time
            sim.graph = graph if mode == "graph" else None
            index = 0
            original_refresh, original_state = (
                getattr(owner, "refresh", None),
                getattr(owner, "state", None),
            )

            def refresh(*a, **kw):
                nonlocal index
                original_refresh(*a, **kw)
                collect("refresh", run, index)
                index += 1

            def state(mode):
                nonlocal index
                original_state(mode)
                if mode in ("trial_step", "anchor_accept"):
                    collect(mode, run, index)
                    index += 1

            if mode == "eager":
                owner.refresh, owner.state = refresh, state
            try:
                sim.step()
                collect("final", run, index)
            finally:
                if mode == "eager":
                    owner.refresh, owner.state = original_refresh, original_state
            print("REPLAY", run, flush=True)
    differences = []
    for mode in modes:
        reference = [r for r in all_rows if r["run"] == mode + "-0"]
        for repeat in range(1, args.repeats):
            other = [r for r in all_rows if r["run"] == f"{mode}-{repeat}"]
            for left, right in zip(reference, other):
                changed = [k for k in left if k not in ("run",) and left[k] != right[k]]
                if changed:
                    delta = {}
                    for key in changed:
                        if key in arrays[left["run"], left["index"]]:
                            x, y = (
                                arrays[left["run"], left["index"]][key],
                                arrays[right["run"], right["index"]][key],
                            )
                            delta[key] = (
                                float(
                                    np.max(
                                        np.abs(x.astype(float) - y.astype(float)),
                                        initial=0,
                                    )
                                )
                                if x.shape == y.shape
                                else "shape"
                            )
                    differences.append(
                        dict(
                            mode=mode,
                            repeat=repeat,
                            index=left["index"],
                            stage=left["stage"],
                            changed=changed,
                            max_difference=delta,
                        )
                    )
    result = dict(
        frame=args.frame,
        rf=args.rf,
        solver=args.solver,
        worlds=args.worlds,
        rows=all_rows,
        differences=differences,
    )
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(differences[:8], indent=2), flush=True)
    if differences:
        raise SystemExit("Determinism check failed; see report.json")


if __name__ == "__main__":
    main()
