"""Compare identical complete grasp-frame replays, including keyed contacts."""

# ruff: noqa: E402
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "experiments/grasp")]
from grasp_input import load_input
from state_snapshot import snapshot, restore
from simulate_grasp import set_grasp_targets, trace_outer
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings


def incidence_order(solver, keys):
    """Read occupied row intervals only. Reserved capacity contains stale slots."""
    assembly = solver.assembly.data
    ends = assembly.contact_ends[0].numpy()
    starts = solver.local.data.contact_offsets[0, :len(ends)].numpy()
    sources = assembly.contact_sources[0, :int(ends.max(initial=0))].numpy()
    occupied = [sources[a:b] for a, b in zip(starts, ends, strict=True) if b > a]
    codes = np.concatenate(occupied) if occupied else np.empty(0, np.int32)
    return np.column_stack((keys[:, codes // 4].T, codes % 4))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=43)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--worlds", type=int, default=1)
    parser.add_argument("--outer", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model, motion, _ = load_input()
    sim = Simulation(
        model, num_envs=args.worlds,
        cfg=SimulationCfg(
            dt=1 / 120, sweeps=args.outer,
            solver=SolverSettings(inner=5, residual_forwarding=args.rf),
        ),
        cache_capacity=1048576,
    )
    sim.enable_graph()
    graph = sim.graph
    solver = sim.execution.solvers[0]
    for frame in range(1, args.frame + 1):
        set_grasp_targets(sim, model.rest, motion, frame)
        if frame < args.frame:
            sim.step()
    saved, entry_time = snapshot(sim), sim.time
    all_rows, arrays = [], {}

    def replay(mode, run):
        restore(sim, saved)
        sim.time = entry_time
        sim.graph = graph if mode == "graph" else None
        index = 0

        def collect(stage):
            nonlocal index
            data = {}
            # Each world has independent scratch. Only compare intermediate
            # stages in the observed world, and compare all completed worlds.
            worlds = sim.worlds if stage == "final" else sim.worlds[:1]
            for wi, world in enumerate(worlds):
                state = sim.execution.solvers[wi].integration
                suffix = f"_w{wi}" if wi else ""
                for name in ("anchor", "velocity", "trial"):
                    data[name + suffix] = getattr(state, name)[0].numpy()
                history = world.contact_history
                slots = history.rows[:int(history.control[1])].numpy()
                slots = slots[slots >= 0]
                keys = history.keys.numpy()
                active = keys[:, slots].T
                order = np.lexsort(active.T[::-1])
                slots = slots[order]
                data["keys" + suffix] = active[order]
                data["state" + suffix] = history.state.numpy()[slots]
                for name in ("data", "weights"):
                    data[name + suffix] = getattr(history, name).numpy()[:, slots].T
                if stage == "final":
                    for name, values in world.contact_snapshot().items():
                        data[f"export_w{wi}_{name}"] = values
                if stage == "refresh":
                    data["incidence_order"] = incidence_order(solver, keys)
            keys = data["keys"]
            row = dict(run=run, stage=stage, index=index, contacts=len(keys),
                       duplicate_keys=len(keys) - len(np.unique(keys, axis=0)))
            for name, value in data.items():
                row[name] = hashlib.sha256(value.tobytes()).hexdigest()
            arrays[run, index] = data
            all_rows.append(row)
            index += 1

        if mode == "eager":
            with trace_outer(solver, collect):
                sim.step()
        else:
            sim.step()
        collect("final")
        print("REPLAY", run, flush=True)

    modes = ("graph", "eager")
    for mode in modes:
        for repeat in range(args.repeats):
            replay(mode, f"{mode}-{repeat}")
    differences = []
    for mode in modes:
        reference = [r for r in all_rows if r["run"] == mode + "-0"]
        for repeat in range(1, args.repeats):
            other = [r for r in all_rows if r["run"] == f"{mode}-{repeat}"]
            for left, right in zip(reference, other, strict=True):
                changed = [k for k in left if k != "run" and left[k] != right[k]]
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
        solver="pcg",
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
