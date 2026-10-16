"""Render recorded independent G1 body poses beside the saved MuJoCo reference.

All mesh simplification and rendering are offline presentation only. Never use
joint-coordinate FK to reconstruct Vertex poses: it would hide joint drift.
"""

# ruff: noqa: E402

import argparse
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

sys.path[:0] = ["src", "scripts"]
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from render_grasp_iterations import font
from vertex_lab.model.body_model import rotation
from vertex_lab.model.robot import load_urdf


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("urdf", type=Path)
    args = parser.parse_args()
    root = ET.parse(args.urdf).getroot()
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            link.remove(collision)
        for visual in link.findall("visual"):
            visual.tag = "collision"
            for mesh in visual.findall(".//mesh"):
                mesh.set(
                    "filename", str((args.urdf.parent / mesh.get("filename")).resolve())
                )
    visual_path = args.case / "render-geometry.urdf"
    visual_path.write_text(ET.tostring(root, encoding="unicode"))
    geometry = load_urdf(visual_path)
    inertial_path = args.case / "g1-inertial.urdf"
    robot = load_urdf(inertial_path)
    order = {body.name: i for i, body in enumerate(robot.bodies)}
    poses = np.load(args.case / "vertex.npz")["poses"]
    reference_q = np.load(args.case / "reference.npz")["q"]
    model = mujoco.MjModel.from_xml_path(str(inertial_path.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    metadata = json.loads((args.case / "result.json").read_text())
    dt = metadata["dt"]
    centers = {
        body.name: (body.translation - data.xpos[model.body(body.name).id])
        @ data.xmat[model.body(body.name).id].reshape(3, 3)
        for body in robot.bodies
    }
    addresses = [model.joint(joint.name).qposadr[0] for joint in robot.joints]
    meshes = []
    for body in geometry.bodies:
        mesh = trimesh.Trimesh(body.points, body.triangles, process=False)
        if len(mesh.faces) > 350:
            mesh = mesh.simplify_quadric_decimation(face_count=350)
        meshes.append((body, np.asarray(mesh.vertices), np.asarray(mesh.faces)))

    eye = np.array([2.5, -4.0, 1.2])
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    initial = np.concatenate([body.world_points() for body in geometry.bodies])
    center = (initial.min(0) + initial.max(0)) / 2
    scale = 440 / max(np.ptp(initial @ right), np.ptp(initial @ up))
    width, height = 1200, 700
    output = args.case / "comparison.mp4"
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "30",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for frame, pose in enumerate(poses):
            data.qpos[addresses] = reference_q[frame]
            mujoco.mj_forward(model, data)
            image = Image.new("RGB", (width, height), "#edf1f4")
            draw = ImageDraw.Draw(image)
            for side in range(2):
                polygons = []
                for body, points, faces in meshes:
                    if side == 0 and body.name in order:
                        p = pose[order[body.name]]
                        q = points @ rotation(p[3:]).T + p[:3]
                    elif side == 1 and body.name in order:
                        bid = model.body(body.name).id
                        # Geometry is relative to Vertex's merged COM. MuJoCo's
                        # imported merged COM differs; use the link transform.
                        q = (points + centers[body.name]) @ data.xmat[bid].reshape(
                            3, 3
                        ).T + data.xpos[bid]
                    else:
                        q = points @ rotation(body.quaternion).T + body.translation
                    relative = q - center
                    xy = np.c_[
                        300 + side * 600 + relative @ right * scale,
                        370 - relative @ up * scale,
                    ]
                    depth = relative @ eye
                    v = q[faces]
                    normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
                    normals /= np.maximum(
                        np.linalg.norm(normals, axis=1, keepdims=True), 1e-20
                    )
                    light = 0.5 + 0.5 * abs(normals @ np.array([0.3, -0.5, 0.8124]))
                    color = np.array([65, 130, 183] if side == 0 else [63, 155, 115])
                    for i, face in enumerate(faces):
                        polygon = xy[face]
                        if (
                            polygon[:, 0].min() < side * 600
                            or polygon[:, 0].max() >= (side + 1) * 600
                        ):
                            continue
                        polygons.append(
                            (
                                depth[face].mean(),
                                polygon,
                                tuple((color * light[i]).astype(int)),
                            )
                        )
                for _, polygon, color in sorted(polygons, key=lambda item: item[0]):
                    draw.polygon(list(map(tuple, polygon)), fill=color)
            draw.rectangle((0, 0, width, 108), fill="#152433")
            draw.text(
                (20, 12), "Vertex: recorded body poses", font=font(24), fill="white"
            )
            reference_label = (
                "MuJoCo RK4 refined reference"
                if "reference_integrator" in metadata
                else "MuJoCo CPU reference"
            )
            draw.text((620, 12), reference_label, font=font(24), fill="white")
            draw.text(
                (20, 48),
                f"{args.case.name} | physical time {frame * dt * 1000:.0f} ms | {1 / (30 * dt):.1f}x slow motion",
                font=font(21),
                fill="#c3d8e8",
            )
            draw.text(
                (20, 78),
                "Fixed base; no gravity/contact/limits; "
                + (
                    "mass, COM, inertia and initial velocity verified"
                    if metadata.get("equivalent_inertia_verified")
                    else "merged inertia differs: qualitative reference"
                ),
                font=font(18),
                fill="#c3d8e8",
            )
            draw.line((600, 108, 600, height), fill="#a0aeb8", width=2)
            extent = np.max(np.linalg.norm(pose[:, :3] - poses[0, :, :3], axis=1))
            draw.rectangle((0, height - 65, width, height), fill="#152433")
            draw.text(
                (20, height - 56),
                f"Fixed camera | maximum body COM travel: {extent:.4g} m",
                font=font(20),
                fill="white",
            )
            draw.text(
                (20, height - 30),
                "Original URDF visual meshes, simplified only for rendering; bodies outside view are not recentered",
                font=font(16),
                fill="#c3d8e8",
            )
            process.stdin.write(np.asarray(image).tobytes())
            if frame in (0, 50, 100):
                image.save(args.case / f"comparison-{frame:03d}.png")
    finally:
        process.stdin.close()
    assert process.wait() == 0
    print(output)


if __name__ == "__main__":
    main()
