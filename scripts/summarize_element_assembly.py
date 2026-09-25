"""Preserve measured assembly evidence and a motion comparison."""

import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text())


def paired(name):
    rows = read("results/" + name + ".json")
    for r in rows:
        r["scope"] = (
            "Matched saved state, dt=1/480, 50 sweeps, complete physical substep including preparation/search/DAT/history/integration/status/completion. Restore/render/compile excluded. All state, history and search/BVH buffers restored; contact atomic ordering may still differ."
        )
        for key in ("cached", "uncached"):
            r[key].pop("counts", None)
    return rows


def run():
    dynamic = []
    histories = []
    folders = (
        "linearized-dynamic-native",
        "element-assembly-dynamic-1",
        "element-assembly-dynamic-8",
    )
    for folder in folders:
        s = read(f"results/{folder}/summary.json")
        rows = read(f"results/{folder}/metrics.json")
        hold = [r for r in rows if r["frame"] >= 156]
        dynamic.append(
            dict(
                folder=folder,
                status=s["status"],
                frames=s["frames_completed"],
                worlds=s["worlds"],
                batch_ms_p50=s["complete_substep_ms_p50"],
                world_substeps_per_second=s["world_substeps_per_second"],
                first_inversion_frame=next(
                    (r["frame"] for r in rows if r["negative_tets"]), None
                ),
                worst_volume_ratio=s["worst_min_tet_volume_ratio"],
                worst_depth_mm=s["worst_contact_depth_mm"],
                bilateral_loaded_frames=sum(all(r["loaded_contacts"]) for r in hold),
                hold_frames=len(hold),
                world_position_difference_m=s.get("world_position_difference_m"),
            )
        )
        with np.load(ROOT / f"results/{folder}/trajectory.npz") as a:
            histories.append({k: a[k].copy() for k in a.files})
    frames = [62, 110, 204]
    if all(len(h["q"]) > max(frames) for h in histories):
        points = (
            np.concatenate([h["q"][frames].reshape(-1, 3) for h in histories]) * 1000
        )
        lo, hi = points.min(0) - 10, points.max(0) + 10
        fig = plt.figure(figsize=(13, 11))
        for row, (name, h) in enumerate(
            zip(
                (
                    "Native 1 world (prior run)",
                    "Element assembly 1 world",
                    "Element assembly 8 worlds / world 0",
                ),
                histories,
            )
        ):
            for col, frame in enumerate(frames):
                ax = fig.add_subplot(3, 3, 3 * row + col + 1, projection="3d")
                for g, color in enumerate(("#79bcdc", "#dd986e", "#b39ad4")):
                    faces = h["tri"][h["group"][h["tri"][:, 0]] == g]
                    ax.add_collection3d(
                        Poly3DCollection(
                            h["q"][frame][faces] * 1000,
                            facecolor=color,
                            edgecolor="none",
                        )
                    )
                ax.set(
                    xlim=(lo[0], hi[0]),
                    ylim=(lo[1], hi[1]),
                    zlim=(lo[2], hi[2]),
                    title=f"{name} | frame {frame}",
                    zlabel="mm",
                )
                ax.set_box_aspect(hi - lo)
                ax.view_init(23, -64)
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(ROOT / "results/element-assembly-motion.png", dpi=140)
        plt.close(fig)
    files = [
        "src/vertex_lab/" + name + ".py"
        for name in (
            "element_assembly",
            "tile_element_contributions",
            "tile_linearized",
            "linearized_material",
            "tile_sweep",
            "runtime",
        )
    ]
    files += [
        "scripts/" + name + ".py"
        for name in (
            "compare_material_cache",
            "evaluate_linearized",
            "profile_element_assembly",
            "simulate_grasp",
            "summarize_element_assembly",
        )
    ]
    files += [
        "tests/" + name + ".py"
        for name in (
            "check_linearized",
            "check_linearized_small",
            "check_linearized_lifecycle",
            "check_element_assembly_worlds",
            "linearized_reference",
        )
    ]
    result = dict(
        algorithm="Moto-style final element force/diagonal contributions; corner source lists shared across components, compensated numerical-only reduction directly into vertex force/diagonal. Original full factored neighbor response, same equation and one vertex update as prior linearized. Full canonical matrix and scalar-index prototypes are separate comparisons. No strong-local iterations; not native nonlinear VBD equivalence.",
        sources={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files},
        validation={
            k: read("results/element_assembly-" + k + ".json")
            if k in ("small", "lifecycle")
            else read("results/element-assembly-" + k + ".json")
            for k in ("small", "lifecycle", "worlds")
        },
        native_validation=read("results/element_assembly-check.json"),
        paired_native=paired("element-assembly-paired-native"),
        paired_linearized=paired("element-assembly-paired-linearized"),
        same_state=read("results/element-assembly-states.json"),
        stages=read("results/element-assembly-stages.json"),
        scalar_prototype=dict(
            paired_native=paired("element-assembly-paired-native-scalar"),
            paired_linearized=paired("element-assembly-paired-linearized-scalar"),
            stages=read("results/element-assembly-stages-scalar.json"),
        ),
        full_matrix_prototype=dict(
            paired_native=paired("element-assembly-paired-native-full"),
            paired_linearized=paired("element-assembly-paired-linearized-full"),
            stages=read("results/element-assembly-stages-full.json"),
        ),
        dynamic=dynamic,
        limits=[
            "Native dynamics reference is a previous recorded run; fresh dynamic timing is not a paired speed comparison.",
            "Existing viewer temporarily suspended during measurements and resumed; shared desktop graphics and unlocked clocks remain.",
            "Isolated fixed-state stage timings are not additive explanations of evolving complete-step times.",
            "Original nonlinear residual uses last-solve contact geometry, not a re-detected endpoint KKT certificate.",
            "Material assembly consistency does not resolve contact-order trajectory divergence, inversions or grasp failure.",
            "Native default and open throughput/physics/reproducibility tickets remain unchanged.",
        ],
        commands=[
            "VERTEX_TEST_PIPELINE=element_assembly .venv/bin/python tests/check_linearized.py",
            "VERTEX_TEST_PIPELINE=element_assembly .venv/bin/python tests/check_linearized_small.py",
            "VERTEX_TEST_PIPELINE=element_assembly .venv/bin/python tests/check_linearized_lifecycle.py",
            ".venv/bin/python tests/check_element_assembly_worlds.py",
            ".venv/bin/python scripts/compare_material_cache.py --kind element_assembly --material-baseline native --worlds 1 8 --repeats 21 --output results/element-assembly-paired-native.json",
            ".venv/bin/python scripts/compare_material_cache.py --kind element_assembly --material-baseline linearized --worlds 1 8 --repeats 21 --output results/element-assembly-paired-linearized.json",
            ".venv/bin/python scripts/profile_element_assembly.py",
            ".venv/bin/python scripts/evaluate_linearized.py --pipeline element_assembly --repeats 5 --output results/element-assembly-states.json",
            ".venv/bin/python scripts/simulate_grasp.py --pipeline element_assembly --sweeps 50 --substeps 4 --frames 204 --worlds 1 --output results/element-assembly-dynamic-1",
            ".venv/bin/python scripts/simulate_grasp.py --pipeline element_assembly --sweeps 50 --substeps 4 --frames 204 --worlds 8 --output results/element-assembly-dynamic-8",
        ],
    )
    (ROOT / "docs/records/element-assembly-results.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(
        json.dumps(
            dict(
                paired_native=[
                    (
                        r["worlds"],
                        r["uncached"]["complete_ms"]["p50"],
                        r["cached"]["complete_ms"]["p50"],
                    )
                    for r in result["paired_native"]
                ],
                paired_linearized=[
                    (
                        r["worlds"],
                        r["uncached"]["complete_ms"]["p50"],
                        r["cached"]["complete_ms"]["p50"],
                    )
                    for r in result["paired_linearized"]
                ],
                dynamic=dynamic,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
