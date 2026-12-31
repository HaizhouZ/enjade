"""Compare single-step CUDA replay with and without vectorized G1 resets."""

import json

import numpy as np
from cuda.bindings import runtime as cu

from enjade.backend import runtime as gpu


def _checked(result):
    if int(result[0]):
        raise RuntimeError(result)
    return result[1] if len(result) > 1 else None


def measure_resets(sim, run, frames, out, *, phase=False):
    """Only change the per-step reset mask. Keep the production solver and recording."""
    if not run.independent:
        raise ValueError("G1 reset benchmark requires independent clocks")
    n = sim.num_envs
    stream = gpu.current_stream().cuda_stream
    print("Preparing native reference", n, flush=True)
    if run.launch(frames).result()["error"]:
        raise RuntimeError("Native reference failed")
    first = run.records[0]
    q, pose = first.positions.numpy(), first.poses.numpy()
    np.savez(out / "trajectory.npz", q=q, pose=pose)
    for rec in run.records:
        np.testing.assert_array_equal(rec.positions.numpy(), q)
        np.testing.assert_array_equal(rec.poses.numpy(), pose)
    if not (np.isfinite(q).all() and np.isfinite(pose).all()):
        raise RuntimeError("Nonfinite reference")
    # Keep a copy of every pre-reset status on device so a failure cannot
    # disappear when its lane restarts. Do the same in the one-step control.
    snapshots = gpu.empty((frames, n, 4), dtype=gpu.int32)
    slots = [snapshots[t] for t in range(frames)]
    marks = [_checked(cu.cudaEventCreate()) for _ in range(2 * frames + 1)]

    def stamp(t):
        _checked(cu.cudaEventRecord(marks[t], stream))

    def ms(a, b):
        return _checked(cu.cudaEventElapsedTime(marks[a], marks[b]))

    def measure(repeat, case, ranks):
        t = np.arange(1, frames + 1)[:, None]
        offsets = np.zeros(n, dtype=int)
        if phase:
            # All lanes traverse exactly the same frames, in different cyclic orders.
            # Use a different random assignment of starting ages for each repeat.
            period = int(case.split("-")[1])
            if case.startswith("mixed"):
                offsets = ranks[0] % period
            ages = (t - 1 + offsets) % period + 1
            masks = ages == period
            final = offsets
        else:
            k = 0 if case in ("window", "step") else round(n * int(case) / 100)
            masks = ranks < k
            # The clock observed at t precedes reset t.
            last = np.maximum.accumulate(np.where(masks, t, 0), axis=0)
            ages = t - np.vstack((np.zeros(n, dtype=int), last[:-1]))
            final = frames - last[-1]
        gpu_masks = gpu.tensor(masks)
        done = [gpu_masks[i] for i in range(frames)]
        run.reset()
        if offsets.any():
            run.launch(offsets)
        stamp(0)
        if case == "window":
            run.launch(frames)
            stamp(2 * frames)
        else:
            for i in range(frames):
                run.launch(1)
                slots[i].copy_(run.state)
                stamp(2 * i + 1)
                if case != "step":
                    run.reset(mask=done[i])
                stamp(2 * i + 2)
        result = run.result()
        elapsed = ms(0, 2 * frames)
        if result["error"]:
            raise RuntimeError(result)
        np.testing.assert_array_equal([w["completed"] for w in result["worlds"]], final)
        row = {
            "repeat": repeat,
            "case": case,
            "count": float(masks.sum() / frames),
            "gpu_ms": elapsed,
            "fps": n * frames * 1000 / elapsed,
            "mean_age": ages.mean(),
        }
        if case != "window":
            state = snapshots.numpy()
            np.testing.assert_array_equal(state[:, :, 1], ages)
            np.testing.assert_array_equal(state[:, :, (0, 2, 3)], 0)
            steps = [ms(2 * i, 2 * i + 2) for i in range(frames)]
            reset = [ms(2 * i + 1, 2 * i + 2) for i in range(frames)]
            row.update(p95_ms=np.percentile(steps, 95), reset_us=np.mean(reset) * 1000)
            np.savez(
                out / f"{repeat}-{case}.npz",
                step_ms=steps,
                reset_ms=reset,
                masks=masks,
                state=state,
            )
        # Compare all valid records, including episode starts, with native replay.
        for i, (end, rec) in enumerate(zip(final + 1, run.records, strict=True)):
            if phase:
                # A reset only replaces row zero. Each lane completed a full cycle.
                end = period + 1
            for key, ref, got in (("q", q, rec.positions), ("pose", pose, rec.poses)):
                actual = got[:end].numpy()
                if not np.array_equal(actual, ref[:end]):
                    raise RuntimeError(
                        (repeat, case, i, key, end, np.abs(actual - ref[:end]).max())
                    )
        print(row, flush=True)
        return row

    rows = []
    try:
        for repeat in range(3):
            rng = np.random.default_rng(724 + repeat)
            ranks = np.array([rng.permutation(n) for _ in range(frames)])
            cases = (
                ["sync-100", "mixed-100", "sync-20", "mixed-20"]
                if phase
                else ["window", "step", "0", "1", "5", "10", "25"]
            )
            for case in rng.permutation(cases).tolist():
                rows.append(measure(repeat, case, ranks))
                (out / "timing.json").write_text(json.dumps(rows, indent=2))
    finally:
        for event in marks:
            _checked(cu.cudaEventDestroy(event))
