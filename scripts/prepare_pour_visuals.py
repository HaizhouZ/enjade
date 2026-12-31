"""Bind Menagerie display meshes to accepted URDF rigid-body poses."""

# ruff: noqa: E402
import argparse
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import json
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enjade.core.layout.body_model import rotation


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--assets", type=Path, required=True)
    a = ap.parse_args()
    data = np.load(a.directory / "trajectory.npz")
    pose = data["body_pose"][0]
    meta = json.loads((a.directory / "run.json").read_text())
    bases = meta.get(
        "robot_bases", [dict(position=[-0.08, 0.475, 0.04], quaternion=[1, 0, 0, 0])]
    )
    references = data["references"][0].reshape(-1, 9)
    if len(bases) != len(references):
        raise ValueError("Robot bases/reference count mismatch")
    result, pieces = {}, []
    urdf = ET.parse(
        Path(__file__).resolve().parents[1] / "examples/assets/panda/panda.urdf"
    ).getroot()
    for arm, (base_info, reference) in enumerate(zip(bases, references)):
        offset = 10 * arm
        names = [f"panda_joint{i}" for i in range(1, 8)] + [
            "panda_finger_joint1",
            "panda_finger_joint2",
        ]
        values = dict(zip(names, reference))
        base = np.eye(4)
        base[:3, 3] = base_info["position"]
        base[:3, :3] = rotation(np.asarray(base_info["quaternion"]))
        transforms = {"panda_link0": base}
        pending = list(urdf.findall("joint"))
        while pending:
            ready = [j for j in pending if j.find("parent").get("link") in transforms]
            if not ready:
                raise ValueError("Disconnected URDF")
            for j in ready:
                origin = j.find("origin")
                t = np.eye(4)
                if origin is not None:
                    t[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    t[:3, :3] = Rotation.from_euler(
                        "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    ).as_matrix()
                motion = np.eye(4)
                if j.get("type") != "fixed":
                    axis = np.fromstring(j.find("axis").get("xyz"), sep=" ")
                    q = values[j.get("name")]
                    if j.get("type") == "prismatic":
                        motion[:3, 3] = axis * q
                    else:
                        motion[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
                transforms[j.find("child").get("link")] = (
                    transforms[j.find("parent").get("link")] @ t @ motion
                )
                pending.remove(j)
        xml = ET.parse(a.assets / "panda.xml").getroot()
        assets = {
            e.get("name", Path(e.get("file")).stem): e.get("file")
            for e in xml.findall("asset/mesh")
        }
        ids = {f"link{i}": i for i in range(8)} | {
            "hand": 7,
            "left_finger": 8,
            "right_finger": 9,
        }
        links = {name: "panda_" + name for name in ids}
        links.update(left_finger="panda_leftfinger", right_finger="panda_rightfinger")
        for body in xml.findall(".//body"):
            name = body.get("name")
            bid = ids[name]
            t = transforms[links[name]]
            for geom in body.findall("geom"):
                if geom.get("class") != "visual":
                    continue
                mesh = trimesh.load_mesh(
                    a.assets / assets[geom.get("mesh")], process=False
                )
                world = mesh.vertices @ t[:3, :3].T + t[:3, 3]
                local = (world - pose[bid + offset, :3]) @ rotation(
                    pose[bid + offset, 3:]
                )
                index = len(pieces)
                result[f"vertices_{index}"] = local.astype(np.float32)
                result[f"faces_{index}"] = mesh.faces.astype(np.int32)
                pieces.append(
                    dict(body=bid + offset, material=geom.get("material", "white"))
                )
    np.savez_compressed(a.directory / "visuals.npz", **result)
    (a.directory / "visuals.json").write_text(
        json.dumps(
            dict(
                source="MuJoCo Menagerie Franka Panda (Apache-2.0); display only",
                pieces=pieces,
            ),
            indent=2,
        )
    )
    print("Bound", len(pieces), "visual pieces")


if __name__ == "__main__":
    main()
