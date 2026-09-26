"""One bounded GPU comparison of native colors and packed worlds/tails.

Host code only packs fixtures. Both numerical paths and all prior preparation
run on GPU. No dynamic-simulation or complete-substep performance claim.
"""

import argparse
import atexit
import json
import os
from pathlib import Path
import signal
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.packing import pack, INT
from vertex_lab.tile_worlds import make_world_stage
from vertex_lab.tile_material_state import make_material_state
from vertex_lab.tile_backend import kernel_resources
from vertex_lab.world_pack import PackedColors


def fixtures(frames, order=None):
    values = [dict(np.load(f"data/native-probes/probe_{f}/sweep.npz")) for f in frames]
    if order is not None:
        from vertex_lab.compact_plan import permute_payload

        values = [permute_payload(p, order)[0] for p in values]
    cap = max(len(p["contact_ids"]) for p in values)
    candidates = max(len(p["dat_candidates"]) for p in values)
    packed = []
    for p in values:
        p = dict(p)
        nc, nk = len(p["dat_candidates"]), len(p["contact_ids"])
        for name in (
            "contact_ids",
            "contact_weights",
            "contact_normals",
            "contact_params",
            "contact_slip_offset",
            "contact_lam",
        ):
            a = p[name]
            p[name] = np.pad(
                a,
                ((0, cap - len(a)), (0, 0)),
                constant_values=-1 if name == "contact_ids" else 0,
            )
        p["dat_candidates"] = np.pad(
            p["dat_candidates"], ((0, candidates - nc), (0, 0))
        )
        i, f = pack(p)
        i[2:4] = (nc, nk)
        header = i[:64].copy()
        fields = list(INT.values())
        chunks = [header]
        cursor = 64
        for index, field in enumerate(fields):
            end = int(i[fields[index + 1]]) if index + 1 < len(fields) else len(i)
            data = i[int(i[field]) : end]
            capacity = (
                cap * 4
                if field == INT["contact_inc"]
                else (
                    len(p["reference"]) * int(header[1])
                    if field == INT["update_ids"]
                    else len(data)
                )
            )
            data = np.pad(data, (0, capacity - len(data)))
            header[field] = cursor
            chunks.append(data)
            cursor += len(data)
        i = np.concatenate(chunks)
        packed.append(
            (
                p,
                [
                    i,
                    f,
                    p["reference"].copy(),
                    np.zeros_like(p["reference"]),
                    np.ones(len(p["reference"]), np.float32),
                    p["contact_lam"],
                    p["contact_params"][:, 0].copy(),
                ],
            )
        )
    first = packed[0][0]
    for p, _ in packed:
        for name in ("tri_indices", "edge_indices", "tet_indices", "particle_colors"):
            if not np.array_equal(p[name], first[name]):
                raise ValueError("Shared work plan requires equal material topology")
    return packed


def marker(value):
    if os.environ.get("VERTEX_GPU_GUARD"):
        print("VERTEX_GPU_EXECUTION_" + value, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=33)
    parser.add_argument("--pause-pid", type=int)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    if args.pause_pid:
        command = Path(f"/proc/{args.pause_pid}/cmdline").read_bytes()
        if b"scripts/simulate.py" not in command or b"--viser" not in command:
            raise ValueError("Only pause the known viewer")
        os.kill(args.pause_pid, signal.SIGSTOP)
        atexit.register(os.kill, args.pause_pid, signal.SIGCONT)
    fs = fixtures((56, 110, 156))
    source = [
        torch.as_tensor(
            np.stack([fs[w % len(fs)][1][i] for w in range(args.worlds)]), device="cuda"
        )
        for i in range(7)
    ]
    p = fs[0][0]
    n, ni, nf, cap = (
        source[2].shape[1],
        source[0].shape[1],
        source[1].shape[1],
        source[5].shape[1],
    )
    blocks = (int(np.bincount(p["particle_colors"]).max()) + 15) // 16
    baseline = {
        stage: make_world_stage(
            args.worlds,
            n,
            ni,
            nf,
            cap,
            len(p["dat_candidates"]),
            stage,
            vertices=16,
            blocks=blocks,
            prepared=True,
            inferred=True,
            contracted_bending=True,
            contiguous=True,
            reuse_indices=True,
        )
        for stage in ("local", "dat", "apply", "dual")
    }
    prepare = make_material_state(
        args.worlds, n, ni, nf, len(p["tri_indices"]), len(p["edge_indices"])
    )
    inverse = None
    if args.compact:
        from vertex_lab.compact_plan import locality_order

        order = locality_order(p)
        inverse = torch.as_tensor(np.argsort(order), device="cuda")
        target_fs = fixtures((56, 110, 156), order)
        # Limit host staging to one fixture; never stack 256 host worlds here.
        target_source = [torch.empty_like(value) for value in source]
        for w in range(args.worlds):
            for index in range(7):
                target_source[index][w].copy_(
                    torch.as_tensor(target_fs[w % 3][1][index], device="cuda")
                )
        target = PackedColors(
            target_source, target_fs[0][0], target_fs[0][1][0][:64], compact=True
        )
        del target_source
    else:
        target = PackedColors(source, p, fs[0][1][0][:64])

    def target_value(index, world):
        value = target.world_value(index, world)
        return value[inverse] if inverse is not None and index in (2, 3, 4) else value

    source_code = target.local.get_kernel_source()
    prefix = "world-pack-compact-check" if args.compact else "world-pack-check"
    Path(f"results/{prefix}.cu").write_text(source_code)
    assert "cp_async_wait<1>" in source_code, "No steady-state overlap generated"
    resource = kernel_resources(target.local, 12288 if args.compact else 9216)
    assert resource["local_bytes_per_thread"] == 0, resource
    print("resource", resource, flush=True)
    if args.compact and resource["registers_per_thread"] > 80:
        raise RuntimeError(
            f"Compact local resource gate failed before execution: {resource}"
        )
    marker("BEGIN")
    prepare(source[0].flatten(), source[1].flatten(), source[2].flatten(0, 1))
    target.prepare()
    rows = []
    for color in range(target.nc):
        baseline["local"](*source, color)
        target.local(*target.args, *target.plan, color)
        proposal = max(
            float((source[3][w] - target_value(3, w)).abs().max())
            for w in range(args.worlds)
        )
        assert proposal <= 1e-7, (color, "proposal", proposal)
        for stage in ("dat", "apply"):
            baseline[stage](*source, color)
            target.stages[stage](*target.args)
        row = {"color": color, "proposal_m": proposal}
        for name, i, tolerance in (
            ("q_m", 2, 1e-7),
            ("d_m", 3, 1e-7),
            ("factor", 4, 2e-5),
        ):
            error = max(
                float((source[i][w] - target_value(i, w)).abs().max())
                for w in range(args.worlds)
            )
            row[name] = error
            assert error <= tolerance, row
        rows.append(row)
        print(row, flush=True)
    baseline["dual"](*source, 0)
    target.stages["dual"](*target.args)
    dual_error = max(
        float((source[5][w] - target_value(5, w)).abs().max())
        for w in range(args.worlds)
    )
    torch.cuda.synchronize()
    marker("END")
    from vertex_lab.compact_plan import implementation_hash

    Path(f"results/{prefix}.json").write_text(
        json.dumps(
            {
                "worlds": args.worlds,
                "frames": [56, 110, 156],
                "compact": args.compact,
                "implementation_sha256": implementation_hash(),
                "plan": target.plan_stats,
                "resources": resource,
                "colors": rows,
                "dual_absolute_difference": dual_error,
                "scope": "prepared native colors; no evolving detection or physics throughput",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
