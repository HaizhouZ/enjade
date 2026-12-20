"""Blender/Cycles presentation of the saved FEM and MPM trajectories.

Run with Python containing bpy 4.3. Rendering only; no animation is synthesized.
"""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import bpy
from mathutils import Vector


def create_optix_scene(samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    if not any(d.use for d in prefs.devices):
        raise RuntimeError("OptiX render device unavailable")
    print("Render devices:", [(d.name, d.use) for d in prefs.devices], flush=True)
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    return scene


def material(name, color, *, roughness=0.3, metallic=0, transmission=0, ior=1.45):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Transmission Weight"].default_value = transmission
    bsdf.inputs["IOR"].default_value = ior
    return mat


def mesh_object(name, vertices, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    for p in mesh.polygons:
        p.use_smooth = True
    return obj


def cylinder(name, a, b, radius, mat):
    a, b = Vector(a), Vector(b)
    delta = b - a
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32, radius=radius, depth=delta.length, location=(a + b) / 2
    )
    obj = bpy.context.object
    obj.name = name
    obj.rotation_euler = delta.to_track_quat("Z", "Y").to_euler()
    obj.data.materials.append(mat)
    bevel = obj.modifiers.new("Machined edge", "BEVEL")
    bevel.width = radius * 0.12
    bevel.segments = 3
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def torus(name, location, major, minor, mat):
    bpy.ops.mesh.primitive_torus_add(
        major_radius=major,
        minor_radius=minor,
        major_segments=96,
        minor_segments=12,
        location=location,
    )
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.append(mat)
    for p in obj.data.polygons:
        p.use_smooth = True
    return obj


def curve(name, points, radius, mat):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = radius
    data.bevel_resolution = 3
    line = data.splines.new("POLY")
    line.points.add(len(points) - 1)
    for p, q in zip(line.points, points):
        p.co = (*q, 1)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(mat)
    return obj


def area(name, position, target, power, size, color):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = power
    light.shape = "DISK"
    light.size = size
    light.color = color
    obj = bpy.data.objects.new(name, light)
    bpy.context.collection.objects.link(obj)
    obj.location = position
    obj.rotation_euler = (
        (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )
    return obj


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame", type=int)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = np.load(args.trajectory / "trajectory.npz")
    scene = create_optix_scene(args.samples)
    scene.cycles.max_bounces = 12
    scene.cycles.transmission_bounces = 10
    scene.cycles.transparent_max_bounces = 12
    scene.render.resolution_x = args.width
    scene.render.resolution_y = int(args.width * 0.75)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("Studio environment")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.32, 0.39, 0.46, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.35
    scene.world = world
    metal = material(
        "Brushed stainless steel", (0.34, 0.38, 0.40), roughness=0.24, metallic=0.9
    )
    dark = material(
        "Graphite mounting hardware",
        (0.025, 0.037, 0.044),
        roughness=0.28,
        metallic=0.6,
    )
    film = material(
        "Translucent TPU film",
        (0.97, 0.99, 0.97),
        roughness=0.035,
        transmission=1,
        ior=1.47,
    )
    nodes = film.node_tree.nodes
    links = film.node_tree.links
    tex = nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = 900
    tex.inputs["Detail"].default_value = 2
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.035
    bump.inputs["Distance"].default_value = 0.000025
    links.new(tex.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], nodes["Principled BSDF"].inputs["Normal"])
    # Thin-sheet approximation: preserve view through a sub-millimetre film,
    # with Fresnel reflections rather than thick-glass internal reflections.
    transparent = nodes.new("ShaderNodeBsdfTransparent")
    geometry = nodes.new("ShaderNodeNewGeometry")
    dot = nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    links.new(geometry.outputs["Normal"], dot.inputs[0])
    links.new(geometry.outputs["Incoming"], dot.inputs[1])
    cosine = nodes.new("ShaderNodeMath")
    cosine.operation = "ABSOLUTE"
    links.new(dot.outputs["Value"], cosine.inputs[0])
    grazing = nodes.new("ShaderNodeMath")
    grazing.operation = "SUBTRACT"
    grazing.inputs[0].default_value = 1
    links.new(cosine.outputs[0], grazing.inputs[1])
    power = nodes.new("ShaderNodeMath")
    power.operation = "POWER"
    power.inputs[1].default_value = 5
    links.new(grazing.outputs[0], power.inputs[0])
    fresnel = nodes.new("ShaderNodeMath")
    fresnel.operation = "MULTIPLY_ADD"
    fresnel.inputs[1].default_value = 0.964
    fresnel.inputs[2].default_value = 0.036
    links.new(power.outputs[0], fresnel.inputs[0])
    mix = nodes.new("ShaderNodeMixShader")
    film_bsdf = nodes["Principled BSDF"]
    film_bsdf.inputs["Transmission Weight"].default_value = 0
    film_bsdf.inputs["Metallic"].default_value = 1
    links.new(fresnel.outputs[0], mix.inputs[0])
    links.new(transparent.outputs[0], mix.inputs[1])
    links.new(film_bsdf.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["Material Output"].inputs["Surface"])
    hem = material(
        "Reinforced ivory seam", (0.67, 0.72, 0.63), roughness=0.37, transmission=0.12
    )
    water = material(
        "Liquid / IOR 1.333",
        (0.46, 0.82, 0.91),
        roughness=0.055,
        transmission=1,
        ior=1.333,
    )
    volume = water.node_tree.nodes.new("ShaderNodeVolumeAbsorption")
    volume.inputs["Color"].default_value = (0.12, 0.62, 0.67, 1)
    volume.inputs["Density"].default_value = 12.0
    water.node_tree.links.new(
        volume.outputs["Volume"],
        water.node_tree.nodes.get("Material Output").inputs["Volume"],
    )
    floor_mat = material(
        "Warm matte studio floor", (0.055, 0.075, 0.085), roughness=0.52
    )
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0.3, 0.3, 0.035))
    bpy.context.object.data.materials.append(floor_mat)
    # Rigid support depiction: the simulated rim is fixed, cables are not separate dynamics.
    for x in (0.125, 0.475):
        cylinder("Support column", (x, 0.37, 0.06), (x, 0.37, 0.66), 0.008, metal)
        cylinder(
            "Foot", (x - 0.055, 0.37, 0.048), (x + 0.055, 0.37, 0.048), 0.016, dark
        )
    cylinder("Top crossbar", (0.105, 0.37, 0.66), (0.495, 0.37, 0.66), 0.011, metal)
    rim = data["bag"][0, data["rim"]]
    torus("Clamping rim", (0.3, 0.3, 0.461), 0.105, 0.0035, metal)
    torus("Soft rim hem", (0.3, 0.3, 0.457), 0.105, 0.0022, hem)
    for index in (0, 6, 12, 18):
        q = rim[index]
        target = np.array([q[0], 0.37, 0.652])
        cylinder("Suspension cable", q + [0, 0, 0.006], target, 0.00085, metal)
        cylinder(
            "Cable attachment",
            target - [0, 0, 0.009],
            target + [0, 0, 0.007],
            0.003,
            dark,
        )
    area(
        "Large softbox", (-0.3, -0.1, 1.15), (0.3, 0.3, 0.32), 65, 0.65, (1, 0.90, 0.78)
    )
    area(
        "Cool edge strip", (0.85, 0.7, 0.85), (0.3, 0.3, 0.3), 90, 0.48, (0.70, 0.85, 1)
    )
    area("Front fill", (0.35, -0.55, 0.55), (0.3, 0.3, 0.3), 20, 0.6, (0.87, 0.94, 1))
    bpy.ops.object.camera_add(location=(0.85, -0.58, 1.02))
    camera = bpy.context.object
    camera.rotation_euler = (
        (Vector((0.3, 0.3, 0.36)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 0.96
    scene.camera = camera
    bag = mesh_object("Simulated FEM bag", data["bag"][0], data["bag_triangles"], film)
    solid = bag.modifiers.new("Physical display thickness 0.5 mm", "SOLIDIFY")
    solid.thickness = 0.0005
    solid.offset = 1
    seam_objects = []
    for sector in (0, 12):
        ids = np.arange(1 + sector, len(data["bag"][0]), 24)
        seam_objects.append(
            (curve("Welded side seam", data["bag"][0, ids], 0.0011, hem), ids)
        )
    liquid = None
    frames = (
        [args.frame]
        if args.frame is not None
        else range(0, len(data["bag"]), args.stride)
    )
    start = time.monotonic()
    for frame in frames:
        bag.data.vertices.foreach_set("co", data["bag"][frame].ravel())
        bag.data.update()
        for obj, ids in seam_objects:
            for point, position in zip(
                obj.data.splines[0].points, data["bag"][frame, ids]
            ):
                point.co = (*position, 1)
        surface = np.load(args.output / "surfaces" / f"liquid-{frame:04d}.npz")
        if liquid is not None:
            old = liquid.data
            bpy.data.objects.remove(liquid, do_unlink=True)
            bpy.data.meshes.remove(old)
        liquid = mesh_object(
            "Reconstructed liquid surface", surface["vertices"], surface["faces"], water
        )
        scene.render.filepath = str((args.output / f"studio-{frame:04d}.png").resolve())
        bpy.context.view_layer.update()
        bpy.ops.render.render(write_still=True)
        print("Rendered", frame, "elapsed", time.monotonic() - start, flush=True)
    bpy.ops.wm.save_as_mainfile(filepath=str((args.output / "scene.blend").resolve()))
    (args.output / "render.json").write_text(
        json.dumps(
            dict(
                renderer="Blender Cycles",
                version=bpy.app.version_string,
                samples=args.samples,
                width=args.width,
                source=str(args.trajectory),
                stride=args.stride,
                description="Same verified FEM/particle trajectory; smooth shading and display thickness on bag, density isosurface for liquid; suspension hardware depicts fixed-rim boundary condition.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
