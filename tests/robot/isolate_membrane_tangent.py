"""Prepare and check isolated historical membrane normal/tangent interventions."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path("results/franka-fixture-attribution")
OUT = ROOT / "membrane-split"


def macro(text, name):
    start = text.index("@T.macro\ndef " + name + "(")
    end = text.find("\n\n@T.macro", start + 1)
    return text[start : end if end >= 0 else len(text)]


def prepare():
    OUT.mkdir(exist_ok=True)
    manifest = {}
    base = ROOT / "source-f2d3798/src/vertex_lab"
    for variant in (
        "new-normal-old-tangent",
        "old-normal-new-tangent",
        "abs-normal-new-tangent",
    ):
        dest = OUT / variant / "src/vertex_lab"
        shutil.copytree(base, dest, ignore=shutil.ignore_patterns("__pycache__"))
        math = (dest / "tile_math.py").read_text()
        action = (dest / "tile_local_pcg.py").read_text()
        if variant == "new-normal-old-tangent":
            archive = Path("results/two-gripper-diagnostic")
            old_math = (archive / "normal_only_math.py").read_text()
            old_action = (archive / "normal_only_action.py").read_text()
            math = math.replace(
                macro(math, "membrane_tangent_coefficients"),
                macro(old_math, "membrane_normal_correction"),
            ).replace(
                macro(math, "membrane_prepared"), macro(old_math, "membrane_prepared")
            )
            action = action.replace(
                macro(action, "elastic_action"), macro(old_action, "elastic_action")
            ).replace(
                "    membrane_tangent_coefficients,", "    membrane_normal_correction,"
            )
        elif variant == "old-normal-new-tangent":
            start = math.index('    scale = T.alloc_var("float32", init=s / J)')
            end = math.index("    for k in T.unroll(3):\n        normal[k]", start)
            math = (
                math[:start]
                + """    # Experimental old normal block; corrected tangent-plane block unchanged.
    scale = T.alloc_var("float32", init=T.max(0.0, s) / J)
    correction[0] = correction[3] - mu - scale * bb
    correction[1] = scale * ab
    correction[2] = correction[3] - mu - scale * aa
"""
                + math[end:]
            )
        else:
            math = math.replace(
                "T.max(0.0, mu + scale * (mid + radius))",
                "T.abs(mu + scale * (mid + radius))",
            ).replace(
                "T.max(0.0, mu + scale * T.max(0.0, mid - radius))",
                "T.abs(mu + scale * T.max(0.0, mid - radius))",
            )
        (dest / "tile_math.py").write_text(math)
        (dest / "tile_local_pcg.py").write_text(action)
        changes = []
        for original in base.rglob("*.py"):
            relative = original.relative_to(base)
            if original.read_bytes() != (dest / relative).read_bytes():
                changes.append(str(relative))
        assert sorted(changes) == ["tile_local_pcg.py", "tile_math.py"] or (
            variant in ("old-normal-new-tangent", "abs-normal-new-tangent")
            and changes == ["tile_math.py"]
        )
        manifest[variant] = dict(
            changed_files=changes,
            sha256={
                p: hashlib.sha256((dest / p).read_bytes()).hexdigest() for p in changes
            },
        )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest)


def dump(source, output):
    sys.path.insert(0, str(source.resolve()))
    # Load the chosen package before the existing checker adds the production src.
    import vertex_lab.tile_math  # noqa: F401
    import torch

    spec = importlib.util.spec_from_file_location(
        "membrane_check", "tests/motosim/check_membrane_geometry.py"
    )
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    rng = np.random.default_rng(630)
    shapes = []
    for _ in range(16):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        for a, b, shear in (
            (1, 1, 0),
            (0.4, 0.8, 0.1),
            (0.8, 1.3, 0.2),
            (1.4, 1.6, 0.3),
        ):
            shapes.append(np.array([[0, 0, 0], [a, 0, 0], [shear, b, 0]]) @ rotation)
    x = np.asarray(shapes, dtype=np.float32)
    n = len(x)
    out = [
        torch.zeros(shape, device="cuda")
        for shape in ((n, 8, 3), (n, 3, 3), (n, 3, 3, 3), (n, 9, 9), (n, 3, 3, 3))
    ]
    check.make_check(n)(torch.from_numpy(x).cuda(), *out)
    geo, force, diagonal, matrix, inverse = [v.cpu().numpy() for v in out]
    for v in out:
        assert torch.isfinite(v).all()
    np.testing.assert_allclose(matrix, matrix.transpose(0, 2, 1), rtol=3e-5, atol=3e-5)
    for c in range(3):
        np.testing.assert_allclose(
            diagonal[:, c],
            matrix[:, 3 * c : 3 * c + 3, 3 * c : 3 * c + 3],
            rtol=3e-5,
            atol=3e-5,
        )
    assert np.linalg.eigvalsh(matrix.astype(float)).min() > -1e-4
    np.savez(output, x=x, force=force, matrix=matrix)
    print(
        dict(source=str(source), cases=n, status="pass", output=str(output)), flush=True
    )


def compare():
    data = {
        name: np.load(OUT / (name + ".npz"))
        for name in ("old", "new", "new-normal-old-tangent", "old-normal-new-tangent")
    }
    errors = {}
    for variant, normal_ref, tangent_ref in (
        ("new-normal-old-tangent", "new", "old"),
        ("old-normal-new-tangent", "old", "new"),
    ):
        d = data[variant]
        np.testing.assert_array_equal(d["x"], data["old"]["x"])
        np.testing.assert_allclose(d["force"], data["old"]["force"], atol=1e-6)
        maximum = 0.0
        for i, x in enumerate(d["x"].astype(float)):
            n = np.cross(x[1] - x[0], x[2] - x[0])
            n /= np.linalg.norm(n)
            pn = np.kron(np.eye(3), np.outer(n, n))
            pt = np.eye(9) - pn
            expected = (
                pn @ data[normal_ref]["matrix"][i] @ pn
                + pt @ data[tangent_ref]["matrix"][i] @ pt
            )
            np.testing.assert_allclose(d["matrix"][i], expected, rtol=3e-5, atol=3e-5)
            maximum = max(maximum, float(np.max(np.abs(d["matrix"][i] - expected))))
        errors[variant] = maximum
    (OUT / "block-verification.json").write_text(json.dumps(errors, indent=2))
    print(errors)


def summarize():
    paths = {
        "old-normal-old-tangent": ROOT / "replay-9b72057",
        "new-normal-new-tangent": ROOT / "replay-f2d3798-dat4",
        **{
            v: OUT / v / "run"
            for v in ("new-normal-old-tangent", "old-normal-new-tangent")
        },
    }
    reference_model = np.load(paths["old-normal-old-tangent"] / "model.npz")
    reference = np.load(paths["old-normal-old-tangent"] / "trajectory.npz")
    from summarize_franka_attribution import summarize as strain_summary
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    results = {}
    motion = np.load("results/test-videos-9b72057/robot_cloth_grasp/scene/motion.npz")
    patch = (
        (motion["group"] == 0)
        & (abs(reference_model["rest"][:, 0] - 22) <= 1)
        & (abs(reference_model["rest"][:, 1] + 17.5) <= 1)
    )
    for name, path in paths.items():
        model = np.load(path / "model.npz")
        trajectory = np.load(path / "trajectory.npz")
        assert set(model.files) == set(reference_model.files)
        for key in model.files:
            np.testing.assert_array_equal(model[key], reference_model[key])
        for key in ("control", "dt"):
            np.testing.assert_array_equal(trajectory[key], reference[key])
        np.testing.assert_array_equal(trajectory["q"][0], reference["q"][0])
        result = strain_summary(path)
        report = json.loads((path / "report.json").read_text())
        result["grasp_passed"] = report.get("grasp_passed")
        height = np.median(trajectory["q"][:, patch, 2], axis=1) * 10
        result["min_hold_patch_height_mm"] = float(height[156:].min())
        results[name] = {k: v for k, v in result.items() if k not in ("maximum", "p99")}
        for ax, values in zip(axes, (result["maximum"], result["p99"], height)):
            ax.plot(values, label=name, linewidth=1.2)
    for ax, title in zip(
        axes,
        (
            "Maximum principal stretch",
            "P99 principal stretch",
            "Grip patch height (mm)",
        ),
    ):
        ax.set_title(title)
        ax.set_xlabel("Frame")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    fig.suptitle("Identical inputs: 20 outer x 5 PCG + RF, dt=1/120, DAT4")
    fig.tight_layout()
    fig.savefig(OUT / "comparison.png", dpi=150)
    (OUT / "comparison.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "dump", "compare", "summarize"))
    p.add_argument("--source", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare()
    elif args.mode == "dump":
        dump(args.source, args.output)
    elif args.mode == "compare":
        compare()
    else:
        summarize()
