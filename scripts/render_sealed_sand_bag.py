"""Render accepted closed FEM sack geometry; no invented granular isosurface."""

import argparse
import json
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector
from PIL import Image, ImageDraw, ImageFont
from render_bag_studio import material, mesh_object, area, curve


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frame", type=int)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--samples", type=int, default=32)
    a = ap.parse_args()
    d = np.load(a.directory / "trajectory.npz")
    meta = json.loads((a.directory / "run.json").read_text())
    out = a.directory / "studio"
    out.mkdir(exist_ok=True)
    # Printed woven packaging, not a rendered sand surface.
    im = Image.new("RGB", (2048, 1280), (189, 164, 119))
    draw = ImageDraw.Draw(im)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    draw.rectangle([185, 170, 1860, 1110], outline=(74, 77, 52), width=8)
    draw.rectangle([185, 220, 1860, 260], fill=(74, 77, 52))
    draw.rectangle([185, 1020, 1860, 1060], fill=(74, 77, 52))
    draw.text(
        (1024, 570),
        "SAND",
        font=ImageFont.truetype(font, 235),
        fill=(56, 62, 44),
        anchor="mm",
    )
    draw.text(
        (1024, 820),
        f"{meta['sand_mass_kg']:.1f} kg",
        font=ImageFont.truetype(font, 110),
        fill=(56, 62, 44),
        anchor="mm",
    )
    im.save(out / "sack-print.png")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    assert any(dev.use for dev in prefs.devices)
    scene.cycles.device = "GPU"
    scene.cycles.samples = a.samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 960
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("Soft daylight")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.30, 0.35, 0.43, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.5
    scene.world = world
    sack = material("Opaque woven polypropylene sack", (0.5, 0.4, 0.25), roughness=0.85)
    nodes, links = sack.node_tree.nodes, sack.node_tree.links
    bsdf = nodes["Principled BSDF"]
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str((out / "sack-print.png").resolve()))
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    coord = nodes.new("ShaderNodeTexCoord")
    uv = nodes.new("ShaderNodeVectorMath")
    uv.operation = "MULTIPLY"
    uv.inputs[1].default_value = (280, 170, 1)
    links.new(coord.outputs["UV"], uv.inputs[0])
    wave = nodes.new("ShaderNodeTexChecker")
    wave.inputs["Scale"].default_value = 1
    wave.inputs["Color1"].default_value = (0.1, 0.1, 0.1, 1)
    wave.inputs["Color2"].default_value = (0.9, 0.9, 0.9, 1)
    links.new(uv.outputs["Vector"], wave.inputs["Vector"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.00018
    links.new(wave.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    floor = material("Concrete", (0.24, 0.25, 0.24), roughness=0.92)
    noise = floor.node_tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 170
    b = floor.node_tree.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.3
    b.inputs["Distance"].default_value = 0.0005
    floor.node_tree.links.new(noise.outputs["Fac"], b.inputs["Height"])
    floor.node_tree.links.new(
        b.outputs["Normal"], floor.node_tree.nodes["Principled BSDF"].inputs["Normal"]
    )
    mesh_object(
        "Physical ground top",
        [[-4, -4, 0.071], [4, -4, 0.071], [4, 4, 0.071], [-4, 4, 0.071]],
        [(0, 1, 2), (0, 2, 3)],
        floor,
    )
    thread = material("Sealed edge thread", (0.18, 0.135, 0.073), roughness=0.85)
    area("Window", (0.1, -0.2, 1.25), (0.3, 0.3, 0.1), 90, 1.0, (1, 0.92, 0.8))
    area("Fill", (0.8, 0.6, 0.8), (0.3, 0.3, 0.1), 35, 0.8, (0.78, 0.87, 1))
    bpy.ops.object.camera_add(location=(0.79, -0.29, 0.60))
    cam = bpy.context.object
    cam.rotation_euler = (
        (Vector((0.3, 0.3, 0.105)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 0.56
    scene.camera = cam
    objects = []
    if "body_pose" in d:
        display = np.load(a.directory / "visuals.npz")
        pieces = json.loads((a.directory / "visuals.json").read_text())["pieces"]
        palette = {
            "white": material(
                "Robot ivory", (0.72, 0.75, 0.76), roughness=0.27, metallic=0.12
            ),
            "off_white": material("Robot off-white", (0.6, 0.63, 0.64), roughness=0.3),
            "black": material("Robot graphite", (0.022, 0.033, 0.039), roughness=0.3),
            "light_blue": material("Robot blue", (0.03, 0.38, 0.61), roughness=0.3),
            "green": material("Robot LED", (0.15, 0.6, 0.25), roughness=0.3),
        }
        for i, piece in enumerate(pieces):
            part = mesh_object(
                f"Robot visual {i}",
                display[f"vertices_{i}"],
                display[f"faces_{i}"],
                palette[piece["material"]],
            )
            part.rotation_mode = "QUATERNION"
            objects.append((part, piece["body"]))
        geo = np.load(a.directory / "geometry.npz")
        robot_bodies = meta["robot_count"] * 10
        shelf = material(
            "Steel shelf", (0.12, 0.17, 0.18), roughness=0.4, metallic=0.25
        )
        for i in range(robot_bodies + 1, d["body_pose"].shape[1]):
            part = mesh_object(
                f"Physical shelf {i}", geo[f"vertices_{i}"], geo[f"faces_{i}"], shelf
            )
            for polygon in part.data.polygons:
                polygon.use_smooth = False
            part.rotation_mode = "QUATERNION"
            objects.append((part, i))
        from render_bag_studio import cylinder

        for xleg in (0.09, 0.51):
            for yleg in (0.46, 0.70):
                cylinder(
                    "Shelf support",
                    (xleg, yleg, 0.071),
                    (xleg, yleg, 0.245),
                    0.012,
                    shelf,
                )
        cam.location = (1.15, -1.45, 1.10)
        cam.rotation_euler = (
            (Vector((0.3, 0.40, 0.33)) - cam.location)
            .to_track_quat("-Z", "Y")
            .to_euler()
        )
        cam.data.ortho_scale = 1.72
        area(
            "Robot fill", (-0.4, -0.5, 1.6), (0.3, 0.4, 0.3), 100, 1.2, (1, 0.95, 0.86)
        )
    obj = mesh_object("Accepted closed FEM sack", d["bag"][0], d["bag_triangles"], sack)
    layer = obj.data.uv_layers.new(name="Panel material coordinates")
    rest = d["bag_rest"]
    uvs = (rest[:, :2] - [0.12, 0.19]) / [0.36, 0.22]
    for poly in obj.data.polygons:
        for loop in poly.loop_indices:
            layer.data[loop].uv = uvs[obj.data.loops[loop].vertex_index]
    rim = d["seam"]
    seam = curve(
        "Continuous sewn closure", d["bag"][0][np.r_[rim, rim[0]]], 0.00065, thread
    )
    frames = [a.frame] if a.frame is not None else range(0, len(d["bag"]), a.stride)
    for frame in frames:
        for part, body in objects:
            pose = d["body_pose"][frame, body]
            part.location = pose[:3]
            part.rotation_quaternion = pose[3:]
        x = d["bag"][frame]
        obj.data.vertices.foreach_set("co", x.ravel())
        obj.data.update()
        for p, q in zip(seam.data.splines[0].points, x[np.r_[rim, rim[0]]]):
            p.co = (*q, 1)
        scene.render.filepath = str((out / f"frame-{frame:04d}.png").resolve())
        bpy.ops.render.render(write_still=True)
        print("Rendered", frame, flush=True)
    (out / "render.json").write_text(
        json.dumps(
            dict(
                frames=list(frames),
                physical_surface="Accepted FEM shell, unchanged positions",
                sand_surface="Not rendered: sealed opaque sack; no liquid isosurface or surface grain decoration",
                material="Woven exterior print and bump are render-only",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
