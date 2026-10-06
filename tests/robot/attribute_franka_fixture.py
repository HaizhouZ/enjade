"""Isolated saved-fixture substitutions; no production/default changes."""

# ruff: noqa: E402
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_franka_fingers as comparison
import numpy as np
from vertex_lab.model import Model

OLD = Path("results/test-videos-9b72057/robot_cloth_grasp/scene")


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument(
        "--variant",
        required=True,
        choices=[
            "material",
            "contact",
            "drive",
            "elastic",
            "damping",
            "bend",
            "membrane",
            "radius",
            "beta",
            "contact_history",
            "contact_damping",
        ],
    )
    p.add_argument("--condition", choices=["full", "nominal"], default="full")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    old = Model.load(OLD / "model.npz").to_length_unit("m")
    model, meta = comparison.fixture.build()
    original = model.clone()
    variant = a.variant
    if variant in ("material", "elastic", "membrane"):
        model.data["tri_materials"][:, :2] = old.data["tri_materials"][0, :2]
    if variant in ("material", "elastic", "bend"):
        model.data["edge_bending_properties"][:, 0] *= 100
    if variant in ("material", "damping"):
        model.data["tri_materials"][:, 2] = old.data["tri_materials"][0, 2]
        model.data["edge_bending_properties"][:, 1] = (
            model.data["edge_bending_properties"][:, 0] * 5e-6
        )
    if variant == "contact":
        model.contact = copy.deepcopy(old.contact)
    if variant == "radius":
        for k in ("radius", "margin", "plane_radius", "plane_margin"):
            setattr(model.contact, k, getattr(old.contact, k))
    if variant == "beta":
        model.contact.beta = old.contact.beta
    if variant == "contact_history":
        model.contact.plane_frozen = old.contact.plane_frozen
    if variant == "contact_damping":
        model.contact.damping = old.contact.damping
    if variant == "drive":
        for j in model.joints[-2:]:
            j.kp, j.kd = old.joints[-1].kp, old.joints[-1].kd
    changes = {
        k: dict(old=vars(original.contact)[k], new=vars(model.contact)[k])
        for k in vars(model.contact)
        if vars(original.contact)[k] != vars(model.contact)[k]
    }
    (a.output / "substitution.json").write_text(
        json.dumps(
            dict(
                source=str(OLD),
                variant=variant,
                contact=changes,
                material_arrays_changed=[
                    k
                    for k in original.data
                    if not np.array_equal(original.data[k], model.data[k])
                ],
                finger_drives=[(j.kp, j.kd) for j in model.joints[-2:]],
            ),
            indent=2,
        )
    )
    model.validate()
    reference = np.array([comparison.fixture.targets(f / 120) for f in range(301)])
    hand = []
    for values in reference:
        robot = comparison.fixture.load_urdf(
            comparison.fixture.ASSET,
            joint_positions=dict(zip(comparison.fixture.JOINT_NAMES, values)),
            stiffness=1e6,
        )
        b = robot.bodies[7]
        hand.append(np.r_[b.translation, b.quaternion])
    if a.condition == "nominal":
        model = comparison.reduce_to_fingers(model)
    comparison.run(model, meta, reference, np.array(hand), a.output, a.condition)


if __name__ == "__main__":
    main()
