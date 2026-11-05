# ruff: noqa: E402
"""URDF transforms, fixed-link inertia merge, serialization and physical scaling."""

import sys

sys.path[:0] = ["src"]
import tempfile
from pathlib import Path

import numpy as np

from vertex_lab.model.joints import JointModel
from vertex_lab.model.scene import Model
from vertex_lab.model.robot import load_urdf


def main():
    r = load_urdf(
        "tests/robot/fixtures/arm.urdf",
        joint_positions={"shoulder": 0.3, "elbow": -0.4},
    )
    assert r.body_ids["world"] == -1 and r.body_ids["tool"] == r.body_ids["lower"]
    assert len(r.bodies) == len(r.joints) == 2
    np.testing.assert_allclose([b.mass for b in r.bodies], [0.1, 0.12])
    m = r.to_model()
    pose = np.array([np.r_[b.translation, b.quaternion] for b in m.bodies])
    for joint, target in zip(m.joints, [0.3, -0.4]):
        C, _, q, _ = JointModel.joint_geometry(joint, pose)
        assert abs(C).max() < 1e-7
        np.testing.assert_allclose(q, target, atol=1e-7)
    m.joints[0].kp = 2
    m.joints[0].kd = 0.2
    m.joints[0].effort = 0.3
    cm = m.to_length_unit("cm")
    back = cm.to_length_unit("m")
    assert cm.joints[0].kp == 20000
    for a, b in zip(m.joints, back.joints):
        for key, value in a.to_dict().items():
            if isinstance(value, (str, bool)):
                assert value == b.to_dict()[key]
            else:
                np.testing.assert_allclose(
                    value, b.to_dict()[key], rtol=2e-7, atol=1e-7
                )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "robot.npz"
        cm.save(path)
        loaded = Model.load(path)
        assert [j.to_dict() for j in loaded.joints] == [j.to_dict() for j in cm.joints]
        source = Path("tests/robot/fixtures/arm.urdf").read_text()
        import xml.etree.ElementTree as ET

        for case in ("negative_size", "negative_inertia", "mimic"):
            root = ET.fromstring(source)
            if case == "negative_size":
                root.find(".//box").set("size", "-1 1 1")
            elif case == "negative_inertia":
                root.find(".//inertia").set("ixx", "-1")
            else:
                ET.SubElement(root.find("joint"), "mimic", joint="elbow")
            urdf = Path(directory) / (case + ".urdf")
            urdf.write_text(ET.tostring(root, encoding="unicode"))
            try:
                load_urdf(urdf)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Invalid input was accepted: {case}")
    print(
        "URDF FK, fixed-link merge, initial coordinates beyond ignored limits, units and roundtrip passed"
    )


if __name__ == "__main__":
    main()
