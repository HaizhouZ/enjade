"""Cycles rendering of accepted Franka/cup/MPM states; no synthesized motion."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import bpy
from mathutils import Vector
from render_bag_studio import material, mesh_object, area


def grain_surface(vertices, faces, materials, unit_vertices, unit_faces):
    """Render-only submillimetre grains on the reconstructed continuum boundary."""
    rng = np.random.default_rng(7821)
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(area[:, None], 1e-20)
    count = 20000
    ids = rng.choice(len(faces), count, p=area / area.sum())
    uv = rng.random((count, 2))
    root = np.sqrt(uv[:, 0])
    bary = np.c_[1 - root, root * (1 - uv[:, 1]), root * uv[:, 1]]
    centers = (tri[ids] * bary[:, :, None]).sum(1) + normals[ids] * 0.0001
    radius = rng.uniform(0.00045, 0.00080, (count, 1, 1))
    shape = rng.uniform(0.8, 1.2, (count, 1, 3))
    points = unit_vertices[None, :, :] * radius * shape
    angle = rng.uniform(0, 2 * np.pi, count)
    xx = points[:, :, 0].copy()
    yy = points[:, :, 1].copy()
    points[:, :, 0] = xx * np.cos(angle[:, None]) - yy * np.sin(angle[:, None])
    points[:, :, 1] = xx * np.sin(angle[:, None]) + yy * np.cos(angle[:, None])
    points += centers[:, None, :]
    indices = unit_faces[None, :, :] + np.arange(count)[:, None, None] * len(
        unit_vertices
    )
    mesh = bpy.data.meshes.new("Sand grain surface detail")
    mesh.from_pydata(points.reshape(-1, 3), [], indices.reshape(-1, 3))
    mesh.update()
    obj = bpy.data.objects.new("Render-only individual sand grains", mesh)
    bpy.context.collection.objects.link(obj)
    for mat in materials:
        mesh.materials.append(mat)
    colors = rng.choice(len(materials), count, p=[0.25, 0.40, 0.25, 0.10])
    mesh.polygons.foreach_set(
        "material_index", np.repeat(colors, len(unit_faces)).astype(np.int32)
    )
    return obj


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    ap.add_argument("--frame", type=int)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument(
        "--detail",
        action="store_true",
        help="Close camera on the sand/bag; render-only",
    )
    ap.add_argument("--width", type=int, default=1440)
    ap.add_argument("--samples", type=int, default=32)
    a = ap.parse_args()
    data = np.load(a.directory / "trajectory.npz")
    sand_bag = "bag" in data
    geo = np.load(a.directory / "geometry.npz")
    out = a.directory / "studio"
    out.mkdir(exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    if not any(d.use for d in prefs.devices):
        raise RuntimeError("OptiX unavailable")
    scene.cycles.device = "GPU"
    scene.cycles.samples = a.samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 12
    scene.cycles.transmission_bounces = 10
    scene.render.resolution_x = a.width
    scene.render.resolution_y = 2 * int(a.width / 3)
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("Studio")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.24, 0.30, 0.35, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.4
    scene.world = world
    white = material("Robot ivory", (0.72, 0.75, 0.76), roughness=0.27, metallic=0.12)
    dark = material(
        "Robot graphite", (0.022, 0.033, 0.039), roughness=0.29, metallic=0.25
    )
    glass = material(
        "Cup glass", (0.91, 0.97, 0.98), roughness=0.025, transmission=1, ior=1.47
    )
    floor = material("Work surface", (0.10, 0.13, 0.14), roughness=0.40)
    water = material(
        "Water with visualization tint",
        (0.49, 0.84, 0.94),
        roughness=0.04,
        transmission=1,
        ior=1.333,
    )
    absorb = water.node_tree.nodes.new("ShaderNodeVolumeAbsorption")
    absorb.inputs["Color"].default_value = (0.08, 0.5, 0.65, 1)
    absorb.inputs["Density"].default_value = 7
    water.node_tree.links.new(
        absorb.outputs[0], water.node_tree.nodes["Material Output"].inputs["Volume"]
    )
    film = None
    bag_object = None
    grain_object = None
    grain_materials = []
    grain_vertices = grain_faces = None
    if sand_bag:
        water = material("Dry sand", (0.53, 0.32, 0.115), roughness=0.88)
        nodes, links = water.node_tree.nodes, water.node_tree.links
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 65
        noise.inputs["Detail"].default_value = 2
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.065, 0.038, 0.012, 1)
        ramp.color_ramp.elements[1].color = (0.12, 0.075, 0.028, 1)
        grains = nodes.new("ShaderNodeTexVoronoi")
        grains.inputs["Scale"].default_value = 85
        links.new(grains.outputs["Color"], ramp.inputs[0])
        links.new(ramp.outputs["Color"], nodes["Principled BSDF"].inputs["Base Color"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.6
        bump.inputs["Distance"].default_value = 0.0006
        links.new(noise.outputs["Fac"], bump.inputs["Height"])
        links.new(bump.outputs[0], nodes["Principled BSDF"].inputs["Normal"])
        grain_materials = [
            material(f"Sand mineral {i}", c, roughness=0.8)
            for i, c in enumerate(
                [
                    (0.10, 0.063, 0.025),
                    (0.15, 0.098, 0.037),
                    (0.22, 0.16, 0.075),
                    (0.07, 0.043, 0.018),
                ]
            )
        ]
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=1)
        unit = bpy.context.object
        grain_vertices = np.array([v.co[:] for v in unit.data.vertices])
        grain_faces = np.array(
            [f.vertices[:] for f in unit.data.polygons], dtype=np.int32
        )
        unit_mesh = unit.data
        bpy.data.objects.remove(unit, do_unlink=True)
        bpy.data.meshes.remove(unit_mesh)
        film = material(
            "Thin plastic film",
            (0.85, 0.95, 0.91),
            roughness=0.13,
            transmission=0,
            metallic=0.0,
        )
        nodes, links = film.node_tree.nodes, film.node_tree.links
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        fresnel = nodes.new("ShaderNodeFresnel")
        fresnel.inputs["IOR"].default_value = 1.47
        mix = nodes.new("ShaderNodeMixShader")
        links.new(fresnel.outputs[0], mix.inputs[0])
        links.new(transparent.outputs[0], mix.inputs[1])
        links.new(nodes["Principled BSDF"].outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], nodes["Material Output"].inputs["Surface"])
        # Visual shelf posts, below the physical shelf outside the bag trajectory.
        from render_bag_studio import cylinder

        for x in (0.42, 0.66):
            for y in (0.17, 0.43):
                cylinder("Shelf leg", (x, y, 0.055), (x, y, 0.22), 0.012, dark)
    objects = []
    has_visuals = (a.directory / "visuals.npz").exists()
    if has_visuals:
        display = np.load(a.directory / "visuals.npz")
        pieces = json.loads((a.directory / "visuals.json").read_text())["pieces"]
        palette = {
            "white": white,
            "off_white": white,
            "black": dark,
            "light_blue": material(
                "Robot blue accent", (0.03, 0.38, 0.61), roughness=0.28
            ),
            "green": material("Robot status LED", (0.15, 0.6, 0.25), roughness=0.3),
        }
        for index, piece in enumerate(pieces):
            obj = mesh_object(
                f"Robot visual {index}",
                display[f"vertices_{index}"],
                display[f"faces_{index}"],
                palette[piece["material"]],
            )
            obj.rotation_mode = "QUATERNION"
            objects.append((obj, piece["body"]))
    for i in range(data["body_pose"].shape[1]):
        if has_visuals and i < 10:
            continue
        mat = (
            glass
            if i in (10, 11) and not sand_bag
            else floor
            if i >= 10
            else dark
            if i in (0, 2, 4, 6, 8, 9)
            else white
        )
        obj = mesh_object(f"Body {i}", geo[f"vertices_{i}"], geo[f"faces_{i}"], mat)
        obj.rotation_mode = "QUATERNION"
        if i in (10, 11) and not sand_bag:
            rim = obj.modifiers.new("Sharp glass rim", "EDGE_SPLIT")
            rim.split_angle = 0.5
        if i >= 10 and sand_bag or i == 12:
            for face in obj.data.polygons:
                face.use_smooth = False
        objects.append((obj, i))
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.015))
    bpy.context.object.data.materials.append(floor)
    area("Key", (-0.2, -0.5, 1.45), (0.2, 0.3, 0.3), 130, 0.8, (1, 0.91, 0.80))
    area("Rim", (0.8, 0.9, 1.2), (0.3, 0.3, 0.35), 170, 0.7, (0.76, 0.88, 1))
    area("Front fill", (1, -0.4, 0.7), (0.25, 0.3, 0.3), 55, 0.6, (0.9, 0.96, 1))
    bpy.ops.object.camera_add(location=(1.10, -1.15, 0.95))
    camera = bpy.context.object
    camera.rotation_euler = (
        (Vector((0.19, 0.31, 0.36)) - camera.location)
        .to_track_quat("-Z", "Y")
        .to_euler()
    )
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.35 if sand_bag else 1.23
    scene.camera = camera
    fluid = None
    start = time.monotonic()
    frames = [a.frame] if a.frame is not None else range(0, len(data["q"]), a.stride)
    for frame in frames:
        for obj, body_id in objects:
            pose = data["body_pose"][frame, body_id]
            obj.location = pose[:3]
            obj.rotation_quaternion = pose[3:]
        if sand_bag:
            if bag_object is not None:
                old_mesh = bag_object.data
                bpy.data.objects.remove(bag_object, do_unlink=True)
                bpy.data.meshes.remove(old_mesh)
            bag_object = mesh_object(
                "Simulated plastic bag", data["bag"][frame], data["bag_triangles"], film
            )
        if fluid is not None:
            mesh = fluid.data
            bpy.data.objects.remove(fluid, do_unlink=True)
            bpy.data.meshes.remove(mesh)
        surface = np.load(a.directory / "surfaces" / f"liquid-{frame:04d}.npz")
        fluid = mesh_object(
            "Actual MPM liquid", surface["vertices"], surface["faces"], water
        )
        if sand_bag:
            if grain_object is not None:
                old_mesh = grain_object.data
                bpy.data.objects.remove(grain_object, do_unlink=True)
                bpy.data.meshes.remove(old_mesh)
            grain_object = grain_surface(
                surface["vertices"],
                surface["faces"],
                grain_materials,
                grain_vertices,
                grain_faces,
            )
        prefix = "frame"
        if a.detail:
            focus = Vector(data["q"][frame].mean(axis=0).tolist()) + Vector(
                (0, 0, 0.025)
            )
            camera.location = focus + Vector((0.33, -0.5, 0.23))
            camera.rotation_euler = (
                (focus - camera.location).to_track_quat("-Z", "Y").to_euler()
            )
            camera.data.ortho_scale = 0.23
            prefix = "detail"
        scene.render.filepath = str((out / f"{prefix}-{frame:04d}.png").resolve())
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
        print("Rendered", frame, "elapsed", time.monotonic() - start, flush=True)
    (out / ("detail-render.json" if a.detail else "render.json")).write_text(
        json.dumps(
            dict(
                renderer="Cycles OptiX",
                samples=a.samples,
                width=a.width,
                stride=a.stride,
                physics_changed=False,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
