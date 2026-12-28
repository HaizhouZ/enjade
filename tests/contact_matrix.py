"""Finite dispatch contracts. Inspect source only, without importing EnJade or running kernels."""
import ast
import csv
import subprocess
import sys
from collections import Counter
from functools import cache
from itertools import combinations_with_replacement, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src/enjade"
BITS = (False, True)
SHAPES = ("mesh", "convex", "sphere", "capsule", "box", "cylinder")
SIMPLEX = ("point", "edge", "triangle")
DISTANCE_PAIRS = tuple(product(SHAPES[1:], SHAPES[1:] + SIMPLEX))
MATERIALS = "solver/_schedule/materials"
BUILD = "solver/_schedule/build"
OUTER = "solver/_schedule/outer"


@cache
def source(module, path=""):
    node = ast.parse((ROOT / f"{module}.py").read_text())
    for part in path.split(".") if path else ():
        node, = (n for n in node.body if getattr(n, "name", None) == part)
    return node


def nodes(tree, kind):
    return (n for n in ast.walk(tree) if isinstance(n, kind))


def branch(tree, predicate, positive=True):
    # Compare syntax trees so parenthesization and quote style have no effect.
    pattern = ast.dump(ast.parse(predicate, mode="eval").body)
    matches = [n for n in nodes(tree, ast.If) if ast.dump(n.test) == pattern]
    if len(matches) > 1:
        matches = [n for n in matches if n in tree.body]
    assert len(matches) == 1, (getattr(tree, "name", tree), predicate)
    return ast.Module(body=matches[0].body if positive else matches[0].orelse, type_ignores=[])


def calls(tree):
    return [ast.unparse(n.func) for n in sorted(nodes(tree, ast.Call), key=lambda n: n.lineno)]


def rejects(tree, predicate):
    raises = (n for n in branch(tree, predicate).body if isinstance(n, ast.Raise))
    assert any(isinstance(n.exc, ast.Call) and ast.unparse(n.exc.func) == "ValueError" for n in raises), predicate


def inventory():
    for module, cls, expected in (
        ("body_model", "BodyMode", "dynamic kinematic static"),
        ("primitive", "PrimitiveKind", "sphere capsule box cylinder"),
        ("joints", "JointKind", "fixed ball revolute prismatic"),
        ("modeling", "SceneCfg", "robot planes cloth solids fem rods mpm fluids obstacles joints contact name"),
    ):
        fields = [n.target.id if isinstance(n, ast.AnnAssign) else ast.literal_eval(n.value)
                  for n in source("model/" + module, cls).body if isinstance(n, (ast.Assign, ast.AnnAssign))]
        assert sorted(fields) == sorted(expected.split()), (cls, set(fields) ^ set(expected.split()))
    for module, names in (("solver/world", "World"), ("solver/rod", "RodState CudaRod"),
                          ("solver/stflip", "FlowState STFLIP"), ("solver/runtime", "Simulation"),
                          ("model/particles", "MPMAlgo"), ("model/cohesion", "BondedSheets"),
                          ("solver/pcg_step", "PCGAlgo"), ("solver/dual_state_step", "DualStateSolve"),
                          ("solver/_schedule/execution", "Execution")):
        for name in names.split():
            assert "disjoint_base" in map(ast.unparse, source(module, name).decorator_list), name


def geometry(ids):
    # Read the shape codes compared by each CuTe selector, independently of host admission.
    assert ids == {"sphere": 0, "box": 1, "capsule": 2, "cylinder": 3}
    ids["convex"] = 4
    assert set(ids) == set(SHAPES[1:])
    assert "canonical_distance" in calls(source("contact/views", "_primitive_distance"))
    assert "pair_distance" in calls(source("contact/views", "canonical_distance"))
    distance = source("contact/geometry", "pair_distance")
    polygon = "kind == 1 or kind == 4 or other == 1 or other == 4"
    curved = "state.pose.shape[2] == 12"
    rigid = branch(distance, "state.pose.shape[2] != 12 and (kind == 3 or other == 3)")
    assert "cylinder_distance" in calls(rigid)
    assert "affine_distance" not in calls(rigid)
    cylinder = source("contact/cylinder", "pair_distance")
    smooth = "kind == 0 or kind == 2 or kind == 3"
    rounded = branch(cylinder, smooth)
    faces = branch(cylinder, smooth, False)
    assert {"mesh_simplex", "canonical_mesh_feature", "canonical_edge_weights"} <= set(calls(cylinder))
    assert "_segment" in calls(source("contact/cylinder", "_triangle"))
    assert "gap = _length(delta)" in ast.unparse(cylinder)
    assert "c.Float32(gap) if separate else 0.0" in ast.unparse(cylinder)
    assert not any(n.module == "enjade.contact.affine_geometry" for n in nodes(source("contact/cylinder"), ast.ImportFrom))
    assert "_box_mesh_distance" in calls(branch(distance, "kind == 1 and b_id < 0"))
    assert "_polygon_distance" in calls(branch(distance, polygon))
    assert "affine_distance" in calls(branch(distance, curved))
    features = source("contact/geometry", "_polygon_distance")
    assert {"_polygon_triangle", "triangle_simplex", "segment_triangle", "mesh_simplex", "_plane_gap", "affine_distance"} <= set(calls(features))
    assert "rigid_support" in calls(source("contact/geometry", "_plane_gap"))
    assert "size if separated else 0.0" in ast.unparse(features)
    assert not list(nodes(features, ast.While))
    assert not list(nodes(distance, ast.While))
    metric = source("contact/affine_geometry", "pair_distance")
    assert "upper = best_lower" not in ast.unparse(metric)
    refinement = source("contact/affine_geometry", "_axis_certificate")
    assert any(
        ast.unparse(n.test) == "disks[side] != 0" and "radial[2] = 0.0" in ast.unparse(n)
        for n in nodes(refinement, ast.If))
    rim = source("contact/affine_geometry", "_rim_certificate")
    assert {"_witness_gap", "update_support"} <= set(calls(rim))
    assert "_rim_certificate" in calls(metric)
    assert "_axis_certificate" in calls(branch(metric, "not done and b_id >= 0"))
    support = source("contact/affine_geometry", "update_support")
    assert "point[2] = 0.0" in ast.unparse(branch(metric, "disks[side] != 0"))
    assert "point[2] = 0.0" in ast.unparse(branch(support, "disks[side] != 0"))
    axial, = (n for n in nodes(support, ast.Assign) if ast.unparse(n.targets[0]) == "axial")
    disk = branch(support, "disks[side] != 0")
    assert ast.unparse(axial.value) == "abs(point[2])" and axial.lineno < disk.body[0].lineno
    assert "half[side] * axial" in map(ast.unparse, nodes(support, ast.BinOp))
    assert not any(n.name in {"_support_distance", "_clear_hull"} for module in ("contact/geometry", "model/opening")
                   for n in nodes(source(module), ast.FunctionDef))
    for dofs in (6, 12):
        fn = distance
        if dofs == 12:
            fn = metric
        else:
            fn = branch(fn, curved, False)
        selector = branch(fn, "a_id >= 0")
        assert "valid" in {ast.unparse(n.test) for n in nodes(fn, ast.If)}
        codes = {side: {ast.literal_eval(n.comparators[0]) for n in nodes(selector, ast.Compare)
                        if ast.unparse(n.left) == f"Shapes[{side}_id, 0]" and isinstance(n.ops[0], ast.Eq)}
                 for side in "ab"}
        if dofs == 12:
            assert all(codes[side] == {ids[k] for k in ("sphere", "capsule", "cylinder")} for side in "ab")
        for (a, b), canonical in product(DISTANCE_PAIRS, BITS):
            if dofs == 6 and "cylinder" in (a, b):
                target = b if a == "cylinder" else a
                if target == "point":
                    path, route = branch(cylinder, "count == 1"), "_point"
                elif target == "cylinder":
                    path, route = branch(rounded, "kind == 3"), "_cylinders"
                elif target in ("sphere", "capsule"):
                    path = branch(branch(rounded, "kind == 3", False), "kind == 0", target == "sphere")
                    route = "_point" if target == "sphere" else "_segment"
                else:
                    path, route = faces, "_triangle"
                    if target in ids:
                        assert "_polygon_triangle" in calls(branch(faces, "other >= 0"))
                assert route in calls(path), (a, b)
            elif a == "box" and b not in ids:
                route = "box"
            elif {a, b} & {"box", "convex"}:
                route = "polygon"
            elif "cylinder" in (a, b):
                route = "disk-interval"
            else:
                assert ids[a] in codes["a"] and (b not in ids or ids[b] in codes["b"]), (dofs, a, b)
                route = "round"
            yield "distance", dofs, a, b, "canonical" if canonical else "raw", route


def features():
    world = source("solver/world", "World")
    loop, = (n for n in nodes(world, ast.For) if ast.unparse(n.target) == "(kind, primitives)")
    assert ast.unparse(loop.iter) == "enumerate((triangles, edges[:, 2:]))", "VT/EE tree order"
    append, = (n for n in nodes(loop, ast.Call) if ast.unparse(n.func) == "self.tree_specs.append")
    assert ast.unparse(append.args[0].elts[0]) == "kind", "tree feature index"
    # Bind exactly the reachable AOT product. EE has no shape endpoints.
    geometry = source("model/scene", "Model.contact_geometry")
    assert {"PrimitiveKind.CYLINDER", "PrimitiveKind.BOX", "b.convex_parts"} <= {
        ast.unparse(n) for n in nodes(geometry, ast.Attribute)}
    flags = {(False, False, False), *((True, m, e) for m, e in product(BITS, repeat=2))}
    area = source("contact/contact_area")
    declared, = (n.value for n in area.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_GEOMETRY")
    assert set(ast.literal_eval(declared)) == flags
    scan_variants = source("contact/dat_refine", "scan_geometry").decorator_list[0]
    scans = {ast.literal_eval(n) for n in scan_variants.args}
    assert scans == {(0, *args) for args in flags} | {(1, a, False, False) for a in BITS}
    for options in sorted(flags):
        yield "geometry-kernel", *options
    runtime = source("contact/runtime_dat")
    for module in (runtime, source("contact/runtime")):
        assert "w.model.contact_geometry" in map(ast.unparse, nodes(module, ast.Attribute))
    scan, = (n for n in nodes(runtime, ast.GeneratorExp) if isinstance(n.elt, ast.Call)
             and ast.unparse(n.elt.func) == "detection._bind" and ast.literal_eval(n.elt.args[0]) == "scan_geometry")
    it, = scan.generators
    assert not it.ifs and ast.unparse(it.iter) == "scan_kinds", "VT/EE scan binding"
    assert ast.unparse(it.target) == ast.unparse(scan.elt.args[1].elts[0]) == "kind"
    kinds, = (n.value for n in nodes(runtime, ast.Assign) if ast.unparse(n.targets[0]) == "scan_kinds")
    assert ast.unparse(kinds) == "tuple((kind for kind, _, _ in w.tree_specs))"
    for kind, handler in enumerate(("closest_triangle", "edge_st")):
        assert handler in calls(branch(source("contact/geometry", "pair_geometry"), "kind == 0", not kind))
        yield "feature", kind, handler


def contacts():
    inventory()
    constants = {n.targets[0].id: n.value for n in source("model/primitive").body if isinstance(n, ast.Assign)}
    rounds = set(ast.literal_eval(constants["ROUND_PRIMITIVES"]))
    abi = constants["SHAPE_KINDS"]
    ids = {k.attr.lower(): ast.literal_eval(v) for k, v in zip(abi.keys, abi.values, strict=True)}
    assert set(ids) == {"sphere", "capsule", "cylinder", "box"}
    assert rounds == {"sphere", "capsule"}
    yield from features()
    distances = tuple(geometry(ids.copy()))
    assert Counter(row[1:5] for row in distances) == Counter(product(
        (6, 12), (*ids, "convex"), (*ids, "convex", *SIMPLEX), ("raw", "canonical")))
    yield from distances
    settings = source("solver/settings", "validate_solver_configuration")
    assert {"MeshBudget.requires_local_grid_contact", "requires_section_lp"} <= set(calls(settings))
    # Resolving per-world defaults must preserve the requested body model.
    binding = source("solver/settings", "world_settings")
    assert not {"affine_bodies", "joint_dat", "point_dat"} & {k.arg for k in nodes(binding, ast.keyword)}
    policy = source("solver/_schedule/policy", "MeshBudget.requires_local_grid_contact")
    assert "model.collision_surfaces" in calls(policy)
    joint = source("model/joint_dat", "JointBlockStep.__init__")
    tests = [n.test for n in nodes(joint, ast.If) if any(isinstance(s, ast.Raise) for s in n.body)]
    mixed, = (n.value for n in nodes(joint, ast.Assign) if ast.unparse(n.targets[0]) == "self.candidate_rows")
    spatial, = (n.value for n in nodes(joint, ast.Assign) if ast.unparse(n.targets[0]) == "spatial")
    assert isinstance(spatial, ast.BoolOp) and isinstance(spatial.op, ast.And)
    assert "mesh_contacts" in set(map(ast.unparse, spatial.values))
    assert "not spatial" in ast.unparse(mixed)
    exclusion = source("solver/world", "World.has_mesh_contact_pairs")
    assert any(ast.unparse(n) == "not joint.collide_connected" for n in nodes(exclusion, ast.UnaryOp))
    route = source("model/joint_dat", "JointBlockStep.rows_kernel")
    assert ast.unparse(branch(route, "self.candidate_rows")) == "return self._call_candidates"
    restrictions = {ast.unparse(n.left): n.comparators[0] for test in [*tests, mixed] for n in nodes(test, ast.Compare)
                    if isinstance(n.ops[0], ast.NotIn)}
    nonround = source("model/body_model", "BodyModel.has_nonround_geometry")
    assert ast.unparse(nonround.body[-1].value) == (
        "bool(self.convex_parts or len(self.collision_surface) or "
        "any((shape.kind not in ROUND_PRIMITIVES for shape in self.primitives)))")
    for module, path in (("_schedule/execution", "_round_rigid"), ("_hybrid_dat/analytic", "_motion_shapes"),
                         ("dual_state_step", "TrialLineSearchAlgo.unsupported_reason")):
        assert any(n.attr == "has_nonround_geometry" for n in nodes(source("solver/" + module, path), ast.Attribute))
    modes = ast.literal_eval(restrictions["b.mode"])
    assert set(modes) == {"static", "dynamic", "kinematic"}
    assert ast.unparse(restrictions["j.kind"]) == "JOINT_ROWS"
    joints, = (ast.literal_eval(n.value) for n in source("model/joint_dat").body
               if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "JOINT_ROWS")
    assert joints == {"ball": (6, 6), "revolute": (12, 12), "fixed": (24, 24), "prismatic": (22, 42)}
    assert any("all((b.mode == 'static' for b in model.bodies))" in ast.unparse(n) for n in tests)
    assert {"model.soft_vertex_count", "body.has_nonround_geometry"} <= {
        ast.unparse(a) for a in nodes(mixed, ast.Attribute)}
    flow = source("solver/stflip", "_FlowKernels._bind_solid")
    assert "_boundary_mesh" in calls(flow)
    assert {"particle_shells", "_primitive_surface"} <= set(calls(source("solver/stflip", "_boundary_mesh")))
    shared = source("model/modeling", "SceneCfg._shared_mpm")
    rejects(shared, "obj.settings is not None and obj.settings != settings")
    rejects(source("model/modeling", "SceneCfg.to_model"), "any(f.settings != fluid.settings for f in flows)")
    prefix = branch(branch(shared, "points"), "exposed")
    assert {"points.insert", "skin_fields.insert"} <= set(calls(prefix))
    assert "particles.point_ids" in map(ast.unparse, nodes(prefix, ast.Attribute))
    # A display/contact mesh may retire without changing material mechanics.
    adapter = source("model/mpm_skin", "replace_proxies")
    assert {"_owners", "VertexTransfer"} <= set(calls(adapter))
    assert not {"split", "_cap", "cut_ligament"} & set(calls(adapter))
    damage = source("model/damage", "Damage")
    resident = source("model/mpm_ligament", "enable_contact_fracture")
    assert "commit" in calls(resident)
    assert "bind_material_load" in calls(source("solver/_schedule/execution", "Execution.bind_frames"))
    assert not {"numpy", "item"} & {n.attr for n in nodes(source("solver/mpm_grid", "bind_material_load"), ast.Attribute)}
    assert "w.contact_snapshot" in calls(source("solver/mpm_grid", "bind_material_load"))
    assert not {"skin_count", "skin_labels", "point_ids", "particle_contacts"} & {
        n.attr for n in nodes(damage, ast.Attribute)
    }
    point = source("solver/dual_state_step", "DualStateSolve._bind_transitions")
    rejects(point, "not w.model.soft_vertex_count or (moving and (not joint_dat))")
    rejects(point, "(w.model.analytic_collision and not joint_dat) or (w.model.data.dat_group is not None and w.model.mpm is None)")

    shapes = SHAPES
    motions = ("dynamic", "kinematic", "static")
    for a, b, m, n, j, collide in product(shapes, shapes, motions, motions, joints, BITS):
        ok = j in joints
        ok &= {m, n} <= set(modes) and (m, n) != ("static", "static")
        route = "mesh" if a == b == "mesh" else "primitive" if {a, b} <= rounds else "mixed"
        if not collide and a == b == "mesh":
            route = "scalar"
        yield "joint", a, m, b, n, j, collide, route if ok else "prescribed"

    endpoints = ("shell", "tet", "rod", "skin", "particles", "fluid", "plane",
                 *(f"{g}-{m}" for g, m in product(shapes, motions)))
    pairs = {(a, b): profile(a, b, rounds) for a, b in product(endpoints, repeat=2)}
    for a, b in combinations_with_replacement(endpoints, 2):
        assert pairs[a, b] == pairs[b, a], (a, b)
        yield "contact", a, b, pairs[a, b]
    shared = branch(source("model/scene", "Model.collision_surfaces"),
                    "m is not None and not m.fem_count and not self.bodies and m.fragment_count == 1 and m.ligament is None")
    assert ast.unparse(shared) == "return (self.surface_triangles[:0], self.surface_edges[:0])"
    contact = source("solver/mpm_transfer", "_field_contact")
    assert "a.labels[p] != a.labels[q]" in map(ast.unparse, nodes(contact, ast.Compare))
    assert "_sample_id" in calls(contact)
    transfer = source("solver/mpm_transfer", "_transfer")
    for stage, kernel in (("== 1", "_index"), ("in (2, 3)", "_field_contact")):
        path = branch(transfer, f"cutlass.const_expr(stage {stage})")
        # Only the first arm belongs to this stage, not the following elifs.
        assert kernel in calls(branch(path.body[0], "_sample_id(a, p) >= 0"))
    recovery = branch(transfer, "cutlass.const_expr(stage == 14)")
    assert "_field_contact" in calls(branch(recovery, "penetrations[sample] != 0"))
    for a, b in product(("particles", "skin"), repeat=2):
        yield "separate-fields", a, b, "particle-contact" if a == b == "particles" else "grid"


def profile(left, right, rounds):
    soft = {"shell", "tet", "rod"}
    grid = {"skin", "particles"}
    kinds = {left, right}
    shapes = {s.split("-")[0] for s in kinds if "-" in s}
    modes = {s.split("-")[1] for s in kinds if "-" in s}
    analytic = shapes - {"mesh"}
    if not kinds.intersection((*soft, *grid, "fluid")) and "dynamic" not in modes:
        return "prescribed"
    if kinds <= grid:
        return "shared-grid"
    if "fluid" in kinds:
        return "shared-mac" if left == right else "partitioned"
    if kinds.intersection(grid):
        if analytic:
            return "grid-scalar"
        if kinds == {"particles", "plane"}:
            return "grid-scalar"
        return "grid-mixed" if shapes or "plane" in kinds else "grid"
    if analytic:
        return "mixed" if kinds.intersection(soft) or shapes - rounds else "analytic"
    if "kinematic" in modes:
        return "joint"
    if kinds <= {*soft, "plane", "mesh-dynamic", "mesh-static"}:
        return "joint" if "dynamic" in modes else "point"
    raise AssertionError((left, right))


def schedule():
    frame = source(MATERIALS, "advance_frame")
    direction = source(OUTER, "_direction")
    stages = ["rod.assemble", "solver.pcg.solve", "solver._mpm.finish_solve"]
    assert [n for n in calls(direction) if n in stages] == stages
    assert "solver.pcg.solve" in [ast.unparse(n.value.func) for n in direction.body
                                  if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
    assert "rod.assemble" in calls(branch(direction, "rod is not None"))
    assert "solver._mpm.finish_solve" in calls(branch(direction, "solver._mpm is not None"))
    for solid, fluid in ((True, True), (False, True), (True, False)):
        route = branch(frame, "solver is None", not solid)
        if solid:
            route = branch(route, "world.flow is None", not fluid)
        expected = (["advance_coupled"] if solid and fluid else []) + ["solver.advance" if solid else "world.flow._record"]
        assert calls(route) == expected, (solid, fluid)
        yield "frame", solid, fluid, *expected
    dat = source(BUILD, "_bind_dat")
    for limits, hybrid in product(("none", "spatial", "scalar"), BITS):
        grid = branch(dat, "owner.grid_limits is not None")
        if limits == "none":
            result = branch(dat, "options.hybrid_dat_coordinates", hybrid)
        else:
            result = branch(grid, "owner.grid_limits.spatial", limits == "spatial")
            if limits == "scalar":
                result = next(n for n in grid.body if isinstance(n, ast.Return))
        target = {"none": "bind" if hybrid else None, "spatial": "bind_mixed_dat", "scalar": "dict"}[limits]
        assert (calls(result) or [None])[0] == target, (limits, hybrid)
        yield "DAT", limits, hybrid, target


def coupling():
    assert calls(source(MATERIALS, "advance_coupled").body[-1]) == ["flow._feedback"]
    iteration = source(MATERIALS, "advance_coupled.iteration")
    for managed, retry, rod in product(BITS, repeat=3):
        path = branch(iteration, "solve is None", not managed)
        if not managed:
            writes = nodes(branch(path, "rod is not None", rod), ast.Assign)
            assert any(ast.unparse(n.targets[0]) == "flow._rod_frame" for n in writes) == rod
        ops = calls(branch(iteration, "retry", retry)) + calls(path)
        expected = ["flow.checkpoint.restore", "flow._feedback"] if retry else []
        expected += ["solve", "flow._record"] if managed else ["_solid", "flow.handle.replay"]
        assert ops == expected, (managed, retry, rod)
        yield "coupling", managed, retry, rod, *ops
    capture = source(OUTER, "OuterSchedule._capture")
    for split, refresh in product(BITS, repeat=2):
        path = branch(capture, "branches is None", not split)
        if not split:
            assert ("solver.refresh_outer" in calls(branch(path, "not refresh_ahead", not refresh))) == (not refresh)
        ops = calls(path)
        assert ops.count("_direction") == 1 and ("gpu.graph_switch" in ops) == split
        yield "capture", split, refresh, "_direction"


def resident():
    bind = source(MATERIALS, "bind_resident")
    assert calls(bind).count("solver.pcg.bind_resident") == 1
    assert isinstance(branch(bind, "rod is None and not op.data.is_mpm").body[0], ast.Return)
    compact = branch(source("solver/pcg_step", "PCGAlgo.__init__"), "data.is_mpm or sections is not None")
    assert "self._bind_operator" in calls(compact)
    rejects(compact, "pcg_radius")
    for rod, mpm, dofs, radius in product(BITS, BITS, (6, 12), range(4)):
        for flag, test, field in ((rod, "rod is not None", "chain"), (mpm, "op.data.is_mpm", "fields")):
            assert (field in {n.arg for n in nodes(branch(bind, test, flag), ast.keyword)}) == flag, field
        blocked = (rod or mpm) and radius
        yield "resident", rod, mpm, dofs, radius, "rejected" if blocked else "compact" if rod or mpm else "BSR"


def storage():
    def layouts(tree):
        return Counter((ast.unparse(n.args[0]), n.args[1].attr) for n in nodes(tree, ast.Call)
                       if ast.unparse(n.func) == "validate_layout")

    assert layouts(source("solver/device_run", "DeviceRunAlgo.__init__")) == Counter(
        (s, "CAPTURE") for s in ("loop", "recording"))
    batch = source(BUILD, "_validate_batch")
    required = {
        "WORLD": "world world.model.data world.contact_history world.plane_history",
        "SOLVER": "batch batch.integration batch.plane_data batch.local_data batch.local_data.plan "
                  "owner.assembly.data owner.assembly.material owner.pcg.workspace owner.dat owner.dat.search_data "
                  "owner.dat.iteration owner.dat.candidates",
    }
    fixed = Counter((name, life) for life, names in required.items() for name in names.split())
    optional = ("world.model.mpm", "batch.rigid_data", "batch.joint_data", "world.contact_sites")
    groups = [layouts(branch(batch, f"{key} is not None")) for key in optional]
    assert layouts(batch) == sum(groups, fixed)
    for flags in product(BITS, repeat=4):
        if flags[2] and not flags[1]:
            continue
        wanted = fixed.copy()
        actual = fixed.copy()
        for key, group, active in zip(optional, groups, flags, strict=True):
            if active:
                actual.update(group)
                wanted[key, "WORLD" if key.startswith("world.") else "SOLVER"] += 1
        if flags[0]:
            wanted["owner.assembly.data.mpm_grid", "SOLVER"] += 1
        assert actual == wanted, (flags, wanted - actual, actual - wanted)
        yield "storage", *flags, actual.total()


def materials():
    scene = source("model/modeling", "SceneCfg._materials")
    for predicate in ("self.fem is not None and (self.cloth or self.solids or self.robot)", "self.joints and not self.obstacles",
                      "self.robot and (self.rods or self.obstacles)"):
        rejects(scene, predicate)
    rejects(branch(scene, "bonds is not None and self.fluids"), "not settings.dynamic_topology")
    spans = source("model/scene", "Model.material_slice")
    assert {ast.literal_eval(n.comparators[0]) for n in nodes(spans, ast.Compare)
            if ast.unparse(n.left) == "material"} == {"body", "fem", "rod", "mpm", "points", "skin"}
    for module, method in (("world", "World._samples"), ("device_run", "RunRecordingAlgo.__init__")):
        assert sum(c.endswith(".sample_layout") for c in calls(source("solver/" + module, method))) == 1

    # Law parameters are independent of the packed layout. Check the Cartesian
    # product here before collapsing equivalent layouts for frame dispatch.
    rod = source("model/cosserat", "CosseratMaterial")
    yields = {n.target.id for n in rod.body if isinstance(n, ast.AnnAssign) and n.target.id.startswith("yield_")}
    packed = source("solver/rod", "RodState.__init__")
    assert yields == {n.attr for n in nodes(packed, ast.Attribute) if n.attr.startswith("yield_")}
    assert yields == {"yield_strain", "yield_twist", "yield_curvature"}
    plastic = source("model/materials", "Plasticity")
    params = {n.target.id for n in plastic.body if isinstance(n, ast.AnnAssign)}
    bound = branch(source(BUILD, "_bind_solver"), "law is not None")
    assert params == {n.attr for n in nodes(bound, ast.Attribute) if ast.unparse(n.value) == "law"}
    settings = source("solver/settings", "validate_solver_configuration")
    rejects(settings, "model.plasticity.fiber_yield is not None and len(model.data.tet_indices)")
    rejects(settings, "model.plasticity.yield_stress is not None and not len(model.data.tet_indices)")
    assert "j2_return" in calls(branch(source("assembly/local", "plastic_metric"), "yield_stress > 0"))
    score = source("model/cut_geometry", "fracture_score")
    rejects(score, "(critical_strain is None) == (plastic_limit is None)")
    rejects(branch(score, "plastic_limit is not None"), "alpha is None")
    for domain in ("mpm", "fem"):
        assert "fracture_score" in calls(source(f"model/{domain}_cut", "plan_fracture"))
    assert "ShellMaterial" in map(ast.unparse, source("model/fiberic_fem", "FibericFEM").bases)
    for geometry, law, bend, rod_flags in product(("shell", "fiberic_fem", "bonded", "tet", "shell+tet"),
                                                ("elastic", "strain", "fiber_yield", "J2"), BITS,
                                                product(BITS, repeat=len(yields))):
        tet = "tet" in geometry
        blocked = (law == "J2" and (not tet or bend)) or (law == "fiber_yield" and tet)
        active = tuple(name for name, on in zip(sorted(yields), rod_flags, strict=True) if on)
        yield "constitutive", geometry, law, bend, active, "rejected" if blocked else "assembled"

    particles = source("model/particles")
    laws = [n.name for n in particles.body if isinstance(n, ast.ClassDef) and "MPMMaterial" in map(ast.unparse, n.bases)]
    plastic, = [n.value for n in particles.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "PLASTIC_LAWS"]
    assert set(map(ast.unparse, plastic.elts)) == set(laws) == {"MPMSnow", "MPMSand", "MPMClay"}
    validate = source("model/particles", "MPMAlgo.validate_samples")
    exposed = branch(validate, "particle_contacts or ids is not None")
    rejects(exposed, "self.settings.continuous_embedding is False")
    assert not {"material", "regions", "is_plastic"} & {n.attr for n in nodes(validate, ast.Attribute)}
    assert ast.unparse(branch(source("model/particles", "MPMAlgo.point_fields"),
                              "self.point_count and self.fields > 1")) == "return self.sample_labels[:self.point_count]"
    for owner, test in (("SparseTransfer", "m.point_fields is not None and cfg.particle_radius_ratio"),
                        ("GridLimits", "labels is not None")):
        init = source("solver/mpm_grid", owner + ".__init__")
        assert "m.point_fields" in map(ast.unparse, nodes(init, ast.Attribute))
        assert "gpu.empty" in calls(branch(init, test))
    # Each law may occur in multiple regions. Project their union onto the packed layout.
    for regions, continuous in product(product(("", "points", "skin", "points+skin"), repeat=1 + len(laws)), BITS):
        layout = set(filter(None, "+".join(regions).split("+")))
        blocked = "points" in layout and not continuous
        yield "material", *zip(["MPMMaterial", *laws], regions), continuous, "rejected" if blocked else "+".join(sorted(layout))


def openings(planners):
    # Check the actual path from each planner to the event-time sweep. No
    # exemption list: every solid contact representation must have a route.
    fem, mpm, rod = "model/fem_cut", "model/mpm_cut", "solver/rod"
    for module, path, required in (
        (fem, "plan_tear", {"_edge_tear", "_try_crack"}), (fem, "_edge_tear", {"_try_crack"}),
        (fem, "plan_fracture", {"_try_crack"}), (fem, "_try_crack", {"plan_cut"}),
        (rod, "RodState._plan_fracture", {"self._plan_cut"}),
        (rod, "RodState._plan_cut", {"self._check_cut_opening"}),
        (mpm, "plan_fracture", {"plan_cut"}), (mpm, "plan_cut", {"_particle_opening", "replace_proxies"}),
        (fem, "plan_cut", {"TopologyChange", "_opening_offset", "support_planes"}),
        (fem, "_opening_offset", {"plane_translation"}),
        (rod, "RodState._check_cut_opening", {"plane_translation"}),
        ("model/mpm_skin", "replace_proxies", {"VertexTransfer"}),
    ):
        fn = source(module, path)
        assert required <= set(calls(fn)), (path, required - set(calls(fn)))
        assert not any(n.attr == "analytic_collision" for n in nodes(fn, ast.Attribute)), path

    # All layouts submit the actual remeshed samples to the solver before publication.
    for module, path in ((fem, "plan_cut"), (mpm, "plan_cut"), (rod, "RodState._plan_cut")):
        plan = source(module, path)
        assert {"opening_gap", "TopologyChange"} <= set(calls(plan))
    migrate = source("model/topology_change", "commit.migrate")
    assert "sim._open_vertices" in calls(branch(migrate, "change.gap and change.vertices is not None"))
    query = source("solver/runtime", "Simulation._open_vertices")
    assert {"dat.advance", "OpeningConflict", "dat.iteration.Next.numpy"} <= set(calls(query))
    assert "dat.advance(True, prescribed=True)" in map(ast.unparse, nodes(query, ast.Call))
    assert "advance" in calls(source("contact/accd", "point_triangle"))
    points = source(mpm, "_particle_opening")
    assert "plane_translation" in calls(points)
    assert "_check_fragment_sweeps" in calls(points)
    layouts = {"fem": ("shell", "tet"), "rod": ("rod",), "mpm": ("points", "skin", "points+skin")}
    for domain, op in planners:
        for layout, obstacle in product(layouts[domain], (*SHAPES, "shell", "tet", "rod", "skin", "points", "plane")):
            if layout == "tet" and op == "tear":
                continue  # plan_tear rejects solid regions before opening.
            route = "dat.advance"
            if domain == "mpm" and obstacle == "points":
                route += "+_check_fragment_sweeps"
            yield "opening", layout, op, obstacle, route


def topology(frames):
    apply = source("model/topology", "Topology._apply")
    plan = source("solver/world", "World._plan_topology")
    rejects(apply, "material not in ('mpm', 'fem', 'rod') or material not in counts")
    planners = {}
    rod, = (n for n in apply.body if isinstance(n, ast.If) and "world._plan_topology" in calls(n))
    assert ast.unparse(rod.test) == "material == 'rod'" and "world._plan_topology" in calls(rod.orelse[0])
    assert "rod._plan_fracture" in calls(rod)
    planners["rod", "fracture"] = "_plan_fracture"
    for domain, path in (("mpm", branch(plan, "material == 'mpm'")),
                         ("fem", branch(plan, "material == 'mpm'", False))):
        table, = nodes(path, ast.Dict)
        for key, value in zip(table.keys, table.values, strict=True):
            assert value.value.id.removesuffix("_cut") == domain
            pair = domain, ast.literal_eval(key)
            assert pair not in planners, pair
            planners[pair] = value.attr
            source(f"model/{domain}_cut", value.attr)
    for op in ("tear", "fracture"):
        fn = source("model/topology", "Topology." + op)
        call, = (n for n in nodes(fn, ast.Call) if ast.unparse(n.func).endswith("._apply"))
        assert ast.literal_eval(call.args[0]) == op
    expected = {"rod": {"fracture": "_plan_fracture"},
                "fem": {"tear": "plan_tear", "fracture": "plan_fracture"},
                "mpm": {"fracture": "plan_fracture"}}
    assert planners == {(k, op): v for k, ops in expected.items() for op, v in ops.items()}, planners
    yield from openings(planners)
    commit = source("model/topology_change", "commit")
    assert "sim.replace_world" in calls(commit)
    assert {"restore_coupling", "copy_material_block"} <= set(calls(source("contact/remap", "restore_edit")))
    assert "restore_edit" in calls(source("model/topology_change", "commit.migrate"))
    assert {"_project_pair", "triangle_projection", "segment_projection"} <= set(calls(source("contact/dat_refine", "_prepare_geometry")))
    for kernel in ("_particle_feedback", "_material"):
        assert "_spin" in calls(source("solver/stflip_coupling", kernel))
    counts, = nodes(source("model/scene", "Model.topology"), ast.Dict)
    domains = tuple(map(ast.literal_eval, counts.keys))
    assert domains == ("fem", "rod", "mpm", "fluid", "body", "joint", "plane")
    rejects(source("model/topology", "Topology.tear"), "material != 'fem'")
    rejects(source("model/fem_cut", "plan_tear"), "region.solid")
    rejects(source("model/fem_cut", "mesh_region"),
            "solid and (host_array(d.tri_materials).any() or host_array(d.edge_bending_properties).any())")
    locked = branch(branch(apply, "world.flow is not None"), "not world.flow.settings.dynamic_topology")
    assert calls(locked) == ["RuntimeError"]
    migrate = source("model/topology_change", "commit.migrate")
    assert "bind_rod" in calls(branch(migrate, "managed"))
    assert "old.bonds._stage_topology" in calls(branch(migrate, "old.bonds is not None"))
    assert calls(branch(migrate, "old.flow is not None"))[:2] == ["old.flow._stage_topology", "bind_checkpoint"]

    # Inspect each independent feedback launch. An elif here silently drops a second material.
    feedback = source("solver/stflip", "_FlowKernels._bind_feedback")
    responses = {}
    for n in feedback.body:
        if isinstance(n, ast.If):
            responses[ast.unparse(n.test)] = {a.attr for a in nodes(n, ast.Attribute) if ast.unparse(a.value) == "kernels"}
    assert responses == {"m is not None and self.shell_count": {"particle_feedback"},
                         "m is not None and m.skin_count": {"material"},
                         "self.world.model.soft_vertex_count": {"feedback"},
                         "self.affine is not None": {"affine", "rigid"}}
    assert "programs().model.mpm_solver.embedding" in calls(branch(feedback, "m is not None and m.skin_count"))
    assert "self.rod.feedback" in calls(source("solver/stflip", "_FlowKernels._feedback"))
    alloc = source("solver/stflip", "_FlowKernels._allocate_grid")
    tests = {ast.unparse(n.targets[0]): ast.unparse(n.value.test) for n in nodes(alloc, ast.Assign)
             if isinstance(n.value, ast.IfExp)}
    assert tests["self.guess"] == "s.coupling_iterations > 1" and tests["self.centroid"] == "s.conservative"
    assert "gpu.zeros" in calls(branch(alloc, "s.coupling_tolerance and self.guess is not None"))
    assert "StepCheckpoint" in calls(branch(source(MATERIALS, "bind_checkpoint"), "flow.guess is not None"))
    guards = set(map(ast.unparse, nodes(source("solver/stflip", "STFLIPSettings.validate"), ast.BoolOp)))
    assert {"self.conservative and (simulation is None or self.air_density)",
            "simulation is None and (self.dynamic_topology or self.coupling_iterations > 1)"} <= guards

    stages = source("solver/stflip", "_FlowKernels._bind_stages")
    coupled = {}
    for n in stages.body:
        if isinstance(n, ast.If):
            coupled.setdefault(ast.unparse(n.test), set()).update(
                a.attr for a in nodes(n, ast.Attribute) if ast.unparse(a.value) == "coupling")
    operations = sorted({op for _, op in planners})
    modes = [("off", False, False), *product(("single", "fixed", "adaptive"), BITS, BITS)]
    for fem, rod, mpm, (mode, editable, conservative), body, joint, plane in product(
            ("", "shell", "bonded", "tet", "shell+tet"), BITS, ("", "points", "skin", "points+skin"),
            modes, ("", "mesh", "analytic", "both"), BITS, BITS):
        fluid = mode != "off"
        scene = (fem, rod, mpm, mode, body, joint, plane, editable, conservative)
        solid = bool(fem or rod or mpm or body)
        if (joint and not body or fem == "bonded" and fluid and not editable
                or not solid and (mode != "single" or editable or conservative)):
            yield "scene", *scene, "unavailable"
            continue
        present = dict(zip(domains, (fem, rod, mpm, fluid, body, joint, plane), strict=True))
        route = frames[solid, fluid]
        if solid and fluid:
            assert "advance_coupled" in route, scene
            required = set()
            if mode != "single":
                required.add("relax")
            if mode == "adaptive":
                required.add("control")
            if conservative:
                required.update(("centroid", "balance"))
            actual = set()
            for enabled, field in ((mode in ("fixed", "adaptive"), "guess"), (mode == "adaptive", "iteration"),
                                   (conservative, "centroid")):
                if enabled:
                    actual.update(coupled[f"self.{field} is not None"])
            assert required == actual, scene
        yield "scene", *scene, *route
        for domain, op in product(domains, operations):
            target = planners.get((domain, op))
            if not present[domain] or (fluid and not editable):
                target = None
            if domain == "fem" and (fem == "shell+tet" or fem == "tet" and op == "tear"):
                target = None
            yield "topology", *scene, domain, op, target or "unsupported"


def audit():
    for check in (materials, coupling, storage, resident):
        yield from check()
    distances = {}
    for row in contacts():
        if row[0] == "distance" and row[4] == "raw":
            distances[row[1:4]] = row[5]
        yield row
    for dofs, shape, feature in product((6, 12), SHAPES[1:], SIMPLEX):
        yield "shape-sweep", dofs, shape, feature, distances[dofs, shape, feature]
    frames = {}
    for row in schedule():
        if row[0] == "frame":
            frames[row[1:3]] = row[3:]
        yield row
    for row in topology(frames):
        if row[0] == "opening" and row[3] in SHAPES[1:]:
            _, layout, op, shape, route = row
            samples = ("point",) if layout in ("points", "skin", "points+skin") else ("triangle",)
            for dofs, feature in product((6, 12), samples):
                yield (*row, dofs, feature, distances[dofs, shape, feature])
        else:
            yield row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Static contracts require assertions enabled")
    rows = audit()
    if "--types" in sys.argv:
        subprocess.run([sys.executable, "-m", "mypy", "--config-file", "tests/typing/mypy.ini"], check=True)
    if "--csv" in sys.argv:
        writer = csv.writer(sys.stdout)
        writer.writerow(("family", "case_and_result"))
        writer.writerows((name, " | ".join(map(str, fields))) for name, *fields in rows)
    else:
        print("Static contracts", dict(Counter(row[0] for row in rows)))
