"""Compare complete GPU graph timings, never sums of concurrent kernel times."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3

import numpy as np


def summarize(root):
    rows = []
    for file in sorted(root.glob("*/run.json")):
        data = json.loads(file.read_text())
        db = file.parent / "profile.sqlite"
        if not db.exists() or data.get("node_frame"):
            continue
        if data.get("error") or not data["finite"]:
            raise RuntimeError(f"Invalid trajectory: {file}")
        with sqlite3.connect(db) as c:
            spans = c.execute(
                "select (g.end-g.start)/1e6 from CUPTI_ACTIVITY_KIND_GRAPH_TRACE g "
                "join CUPTI_ACTIVITY_KIND_RUNTIME r using(correlationId) "
                "where exists(select 1 from NVTX_EVENTS n where n.text like 'frame/%' "
                "and n.start<=r.start and r.end<=n.end)"
            ).fetchall()
            api = c.execute(
                "select (end-start)/1e6 from NVTX_EVENTS where text like 'frame/%'"
            ).fetchall()
        assert len(spans) == len(api) == data["frames"], file
        elapsed = np.asarray(spans).ravel()
        mean = float(elapsed.mean())
        row = dict(
            run=file.parent.name,
            engine=data.get("engine", "vertex_lab"),
            shape=data.get("shape", "triangle_surface"),
            case=data["case"],
            worlds=data["worlds"],
            frames=data["frames"],
            dt=data["dt"],
            gpu_ms=mean,
            gpu_p95_ms=float(np.percentile(elapsed, 95)),
            api_ms=float(np.mean(api)),
            world_steps_s=1000 * data["worlds"] / mean,
            concurrency=data.get("batch_concurrency", 1),
            resident_local=data.get("resident_local_requested", False),
            actual_iterations=data.get("actual_iteration_mean"),
            memory_mb=(
                data["memory_allocated_bytes"] / 1e6
                if "memory_allocated_bytes" in data
                else None
            ),
        )
        rows.append(row)
    (root / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
    if rows:
        with (root / "comparison.csv").open("w") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(
            f"{row['run']}: {row['gpu_ms']:.4f} ms; {row['world_steps_s']:.0f} world-steps/s"
        )
    return rows


def plot(root, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, case in zip(axes, ("box_stacking", "free_flyer_drop")):
        groups = [
            (
                "Newton MJWarp",
                lambda r: r["engine"] == "newton_mjwarp" and r["shape"] == "box",
            ),
            (
                "VertexLab serial batches",
                lambda r: (
                    r["engine"] == "vertex_lab"
                    and r["concurrency"] == 1
                    and not r["resident_local"]
                ),
            ),
            (
                "VertexLab concurrent batches",
                lambda r: (
                    r["engine"] == "vertex_lab"
                    and r["concurrency"] > 1
                    and not r["resident_local"]
                ),
            ),
            (
                "+ resident local (candidate)",
                lambda r: r["engine"] == "vertex_lab" and r["resident_local"],
            ),
        ]
        for label, select in groups:
            selected = sorted(
                [r for r in rows if r["case"] == case and select(r)],
                key=lambda r: r["worlds"],
            )
            if selected:
                ax.plot(
                    [r["worlds"] for r in selected],
                    [r["world_steps_s"] for r in selected],
                    "o-",
                    label=label,
                )
        ax.set(
            xscale="log",
            yscale="log",
            xlabel="Worlds per batch",
            ylabel="World-steps / second",
            title=case,
        )
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)
    fig.suptitle(
        "Complete-step Nsight GPU graphs | RTX 4060 Laptop | different contact solvers"
    )
    fig.savefig(root / "throughput.png", dpi=160)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    plot(a.root, summarize(a.root))
