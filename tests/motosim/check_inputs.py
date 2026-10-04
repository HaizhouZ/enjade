# ruff: noqa: E402
"""Check ported input identity and controller parity without loading MotoSim."""

import sys

sys.path[:0] = ["src", "tests/motosim"]
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
from scenes import ASSETS, CASES, build, targets


def main():
    provenance = json.loads((ASSETS / "provenance.json").read_text())
    source = Path(provenance["source_root"])
    for name, sha in provenance["sha256"].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == sha, name
    tree = ast.parse((source / "cloth_gripper_lift.py").read_text())
    namespace = {"np": np}
    for node in tree.body:
        if isinstance(node, ast.Assign) and all(
            isinstance(t, ast.Name) for t in node.targets
        ):
            try:
                exec(compile(ast.Module([node], []), "reference", "exec"), namespace)
            except NameError:
                pass
        if isinstance(node, ast.FunctionDef) and node.name == "trajectory":
            exec(compile(ast.Module([node], []), "reference", "exec"), namespace)
    for t in np.linspace(0, 3.4, 409):
        np.testing.assert_allclose(
            targets(t), namespace["trajectory"](t), atol=1e-15, rtol=0
        )
    for name in CASES:
        model, meta = build(name)
        assert model.contact.damping == model.contact.plane_damping == 0
        if model.soft_vertex_count:
            assert model.soft_vertex_count == 121
            np.testing.assert_allclose(
                model.data["particle_mass"][:121].sum(), 0.0004, rtol=1e-6
            )
            # Compare physical hinge angle energy to the source plate law.
            triangles = model.data["tri_indices"]
            for edge, length, prop in zip(
                model.data["edge_indices"],
                model.data["edge_rest_length"],
                model.data["edge_bending_properties"],
            ):
                if edge[1] < 0:
                    continue
                adjacent = np.isin(triangles, edge[2:]).sum(1) == 2
                area = model.data["tri_areas"][adjacent].sum()
                angle = 0.37
                native_energy = 0.5 * prop[0] * length * angle**2
                source_energy = 0.5 * meta["bending_Nm"] * length**2 / area * angle**2
                np.testing.assert_allclose(native_energy, source_energy, rtol=2e-6)
        if name == "box_stacking":
            np.testing.assert_allclose([b.mass for b in model.bodies], [1, 1, 1])
            np.testing.assert_allclose(
                [b.translation[2] for b in model.bodies], [0.012, 0.035, 0.058]
            )
        if name == "two_gripper_grasping":
            assert len(model.bodies) == len(model.joints) == 6
            np.testing.assert_allclose(
                [b.mass for b in model.bodies], [0.45, 0.012, 0.012] * 2
            )
            np.testing.assert_allclose(
                [j.target for j in model.joints], list(targets(0)) * 2
            )
        model.validate()
        print(name, "input checks passed", meta["frames"], meta["dt"])
    print("All six ports and 409 controller samples match recorded input contracts.")


if __name__ == "__main__":
    main()
