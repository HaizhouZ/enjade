"""Finite dispatch contracts. Inspect source only, without importing EnJade or running kernels."""

import ast
import csv
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator
from functools import cache
from itertools import combinations_with_replacement, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src/enjade"
BITS = (False, True)
SHAPES = ("mesh", "convex", "sphere", "capsule", "box", "cylinder")
SIMPLEX = ("point", "edge", "triangle")
DISTANCE_PAIRS = tuple(product(SHAPES[1:], SHAPES[1:] + SIMPLEX))
MATERIALS = "execution/scheduler/materials"
BUILD = "api/bindings"
OUTER = "execution/scheduler/outer"


type CodeBlock = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef


@cache
def source(module: str, path: str = "") -> CodeBlock:
    node: CodeBlock = ast.parse((ROOT / f"{module}.py").read_text())
    for part in path.split(".") if path else ():
        (found,) = (n for n in node.body if getattr(n, "name", None) == part)
        assert isinstance(found, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        node = found
    return node


def nodes[T: ast.AST](tree: ast.AST, kind: type[T]) -> Iterator[T]:
    return (n for n in ast.walk(tree) if isinstance(n, kind))


def target_name(node: ast.expr) -> str:
    assert isinstance(node, ast.Name)
    return node.id


def class_source(module: str, path: str) -> ast.ClassDef:
    node = source(module, path)
    assert isinstance(node, ast.ClassDef)
    return node


def decorator_calls(node: ast.ClassDef) -> Iterator[ast.Call]:
    for decorator in node.decorator_list:
        assert isinstance(decorator, ast.Call)
        yield decorator


def literal_string(node: ast.AST) -> str:
    value = ast.literal_eval(node)
    assert isinstance(value, str)
    return value


def attribute_name(node: ast.expr) -> str:
    assert isinstance(node, ast.Attribute)
    return node.attr


def branch(tree: CodeBlock, predicate: str, positive: bool = True) -> ast.Module:
    # Compare syntax trees so parenthesization and quote style have no effect.
    pattern = ast.dump(ast.parse(predicate, mode="eval").body)
    matches = [n for n in nodes(tree, ast.If) if ast.dump(n.test) == pattern]
    if len(matches) > 1:
        matches = [n for n in matches if n in tree.body]
    assert len(matches) == 1, (getattr(tree, "name", tree), predicate)
    return ast.Module(
        body=matches[0].body if positive else matches[0].orelse, type_ignores=[]
    )


def calls(tree: ast.AST) -> list[str]:
    return [
        ast.unparse(n.func)
        for n in sorted(nodes(tree, ast.Call), key=lambda n: n.lineno)
    ]


def rejects(tree: CodeBlock, predicate: str) -> None:
    raises = (n for n in branch(tree, predicate).body if isinstance(n, ast.Raise))
    assert any(
        isinstance(n.exc, ast.Call) and ast.unparse(n.exc.func) == "ValueError"
        for n in raises
    ), predicate


def inventory():
    for module, cls, expected in (
        ("core/layout/body_model", "BodyMode", "dynamic kinematic static"),
        ("core/layout/primitive", "PrimitiveKind", "sphere capsule box cylinder"),
        ("core/layout/joints", "JointKind", "fixed ball revolute prismatic"),
        (
            "api/scene",
            "SceneCfg",
            "robot planes cloth solids fem rods mpm fluids obstacles joints contact name",
        ),
    ):
        fields = [
            target_name(n.target)
            if isinstance(n, ast.AnnAssign)
            else literal_string(n.value)
            for n in source(module, cls).body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
        ]
        assert sorted(fields) == sorted(expected.split()), (
            cls,
            set(fields) ^ set(expected.split()),
        )
    for module, names in (
        ("api/world", "World"),
        ("domains/fem/rod", "RodState"),
        ("api/rod", "CudaRod"),
        ("domains/fluid/stflip", "FlowState"),
        ("api/fluid", "STFLIP"),
        ("api/simulation", "Simulation"),
        ("domains/mpm/particles", "MPMAlgo"),
        ("solver/pcg/pcg_step", "PCGAlgo"),
        ("execution/dual_state_step", "DualStateSolve"),
        ("execution/scheduler/execution", "Execution"),
    ):
        for name in names.split():
            node = source(module, name)
            assert isinstance(
                node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
            )
            assert "disjoint_base" in map(ast.unparse, node.decorator_list), name


def geometry(ids: dict[str, int]):
    # Read the shape codes compared by each CuTe selector, independently of host admission.
    assert ids == {"sphere": 0, "box": 1, "capsule": 2, "cylinder": 3}
    ids["convex"] = 4
    assert set(ids) == set(SHAPES[1:])
    assert "canonical_distance" in calls(
        source("core/geometry/queries/common", "primitive_distance")
    )
    assert "pair_distance" in calls(
        source("core/geometry/queries/common", "canonical_distance")
    )
    distance = source("core/geometry/distance/common", "pair_distance")
    polygon = "kind == 1 or kind == 4 or other == 1 or other == 4"
    curved = "state.pose_extent == 12"
    rigid = branch(distance, "state.pose_extent != 12 and (kind == 3 or other == 3)")
    assert "cylinder_distance" in calls(rigid)
    assert "affine_distance" not in calls(rigid)
    cylinder = source("core/geometry/cylinder/common", "pair_distance")
    smooth = "kind == 0 or kind == 2 or kind == 3"
    rounded = branch(cylinder, smooth)
    faces = branch(cylinder, smooth, False)
    assert {"mesh_simplex", "canonical_mesh_feature", "canonical_edge_weights"} <= set(
        calls(cylinder)
    )
    assert "_segment" in calls(source("core/geometry/cylinder/common", "_triangle"))
    assert "gap = _length(delta)" in ast.unparse(cylinder)
    assert "c.Float32(gap) if separate else 0.0" in ast.unparse(cylinder)
    assert not any(
        n.module == "enjade.core.geometry.affine_geometry.common"
        for n in nodes(source("core/geometry/cylinder/common"), ast.ImportFrom)
    )
    assert "box_mesh_distance" in calls(branch(distance, "kind == 1 and b_id < 0"))
    assert "_polygon_distance" in calls(branch(distance, polygon))
    assert "affine_distance" in calls(branch(distance, curved))
    features = source("core/geometry/distance/common", "_polygon_distance")
    assert {
        "polygon_triangle",
        "triangle_simplex",
        "segment_triangle",
        "mesh_simplex",
        "_plane_gap",
        "affine_distance",
    } <= set(calls(features))
    assert "rigid_support" in calls(
        source("core/geometry/distance/common", "_plane_gap")
    )
    assert "size if separated else 0.0" in ast.unparse(features)
    assert not list(nodes(features, ast.While))
    assert not list(nodes(distance, ast.While))
    metric = source("core/geometry/affine_geometry/common", "pair_distance")
    assert "upper = best_lower" not in ast.unparse(metric)
    refinement = source("core/geometry/affine_geometry/common", "_axis_certificate")
    assert any(
        ast.unparse(n.test) == "disks[side] != 0"
        and "radial[2] = 0.0" in ast.unparse(n)
        for n in nodes(refinement, ast.If)
    )
    rim = source("core/geometry/affine_geometry/common", "_rim_certificate")
    assert {"_witness_gap", "update_support"} <= set(calls(rim))
    assert "_rim_certificate" in calls(metric)
    assert "_axis_certificate" in calls(branch(metric, "not done and b_id >= 0"))
    support = source("core/geometry/affine_geometry/common", "update_support")
    assert "point[2] = 0.0" in ast.unparse(branch(metric, "disks[side] != 0"))
    optional_disks = branch(support, "cutlass.const_expr(disks is not None)")
    assert ast.unparse(optional_disks.body[0]) == "assert disks is not None"
    assert ast.unparse(optional_disks.body[1]) == "disks_active = disks[side] != 0"
    disk = branch(optional_disks, "disks_active")
    assert "point[2] = 0.0" in ast.unparse(disk)
    (axial,) = (
        n for n in nodes(support, ast.Assign) if ast.unparse(n.targets[0]) == "axial"
    )
    assert (
        ast.unparse(axial.value) == "abs(point[2])"
        and axial.lineno < disk.body[0].lineno
    )
    assert "half[side] * axial" in map(ast.unparse, nodes(support, ast.BinOp))
    assert not any(
        n.name in {"_support_distance", "_clear_hull"}
        for module in ("distance", "simplex")
        for n in nodes(source(f"core/geometry/{module}/common"), ast.FunctionDef)
    )
    for dofs in (6, 12):
        fn = distance
        if dofs == 12:
            fn = metric
        else:
            fn = branch(fn, curved, False)
        selector = branch(fn, "a_id >= 0")
        assert "valid" in {ast.unparse(n.test) for n in nodes(fn, ast.If)}
        codes = {
            side: {
                ast.literal_eval(n.comparators[0])
                for n in nodes(selector, ast.Compare)
                if ast.unparse(n.left) == f"Shapes.load({side}_id, 0)"
                and isinstance(n.ops[0], ast.Eq)
            }
            for side in "ab"
        }
        if dofs == 12:
            assert all(
                codes[side] == {ids[k] for k in ("sphere", "capsule", "cylinder")}
                for side in "ab"
            )
        for (a, b), canonical in product(DISTANCE_PAIRS, BITS):
            if dofs == 6 and "cylinder" in (a, b):
                target = b if a == "cylinder" else a
                if target == "point":
                    path, route = branch(cylinder, "count == 1"), "_point"
                elif target == "cylinder":
                    path, route = branch(rounded, "kind == 3"), "_cylinders"
                elif target in ("sphere", "capsule"):
                    path = branch(
                        branch(rounded, "kind == 3", False),
                        "kind == 0",
                        target == "sphere",
                    )
                    route = "_point" if target == "sphere" else "_segment"
                else:
                    path, route = faces, "_triangle"
                    if target in ids:
                        assert "polygon_triangle" in calls(branch(faces, "other >= 0"))
                assert route in calls(path), (a, b)
            elif a == "box" and b not in ids:
                route = "box"
            elif {a, b} & {"box", "convex"}:
                route = "polygon"
            elif "cylinder" in (a, b):
                route = "disk-interval"
            else:
                assert ids[a] in codes["a"] and (
                    b not in ids or ids[b] in codes["b"]
                ), (dofs, a, b)
                route = "round"
            yield "distance", dofs, a, b, "canonical" if canonical else "raw", route


def features():
    # All public models need an activation path and an explicit DAT policy.
    models = source("core/geometry/contact", "ContactModel")
    names = {
        target_name(n.targets[0]): literal_string(n.value)
        for n in models.body
        if isinstance(n, ast.Assign)
    }
    active = source("interactions/contact/__init__", "contact_models")
    assert set(names) == {
        n.attr
        for n in nodes(active, ast.Attribute)
        if ast.unparse(n.value) == "ContactModel"
    }
    assert len(set(names.values())) == len(names)
    routes = {}
    for case in nodes(models, ast.match_case):
        for item in nodes(case.pattern, ast.MatchValue):
            assert isinstance(item.value, ast.Attribute)
            result = case.body[0]
            assert isinstance(result, ast.Return) and result.value is not None
            value = ast.literal_eval(result.value)
            assert value is None or isinstance(value, str)
            routes[item.value.attr] = value
            yield "contact-model", names[item.value.attr], value
    assert routes.keys() == names.keys()
    assert (
        routes["PP"] == routes["MPM_POINT"] == "embedded"
        and routes["MPM_IMPLICIT"] is None
    )
    assert "ContactModel.PP" in ast.unparse(branch(active, "model.mpm_point_pairs"))
    assert "model.mpm_point_pairs" in ast.unparse(
        source("core/budget", "MeshBudget.needs_grid_preclip")
    )
    pressure = source("solver/hybrid_dat/grid", "SolidGrid._bind_pressure")
    for method, kernel in (
        ("_split_fields", "bin_nodes"),
        ("_bind_fields", "field_boundary"),
        ("_bind_pressure", "sample_tool"),
    ):
        path = source("solver/hybrid_dat/grid", "SolidGrid." + method)
        assert kernel in {a.attr for a in nodes(path, ast.Attribute)}
    assert "body_surfaces" in calls(pressure)
    world = source("api/world", "World")
    (loop,) = (
        n
        for n in nodes(world, ast.For)
        if ast.unparse(n.target) == "(kind, primitives)"
    )
    assert ast.unparse(loop.iter) == "enumerate((triangles, edges[:, 2:]))", (
        "VT/EE tree order"
    )
    (append,) = (
        n
        for n in nodes(loop, ast.Call)
        if ast.unparse(n.func) == "self.tree_specs.append"
    )
    assert isinstance(append.args[0], ast.Tuple)
    assert ast.unparse(append.args[0].elts[0]) == "kind", "tree feature index"
    # Bind exactly the reachable AOT product. EE has no shape endpoints.
    geometry = source("api/model", "Model.contact_geometry")
    assert {"PrimitiveKind.CYLINDER", "PrimitiveKind.BOX", "b.convex_parts"} <= {
        ast.unparse(n) for n in nodes(geometry, ast.Attribute)
    }
    flags = {(False, False, False), *((True, m, e) for m, e in product(BITS, repeat=2))}
    for kernel in ("ResponseGeometryKernel", "PersistentGeometryKernel"):
        response = class_source("interactions/contact/response_ops/kernel", kernel)
        (variants,) = (
            d for d in decorator_calls(response) if ast.unparse(d.func) == "variants"
        )
        assert all(isinstance(spec, ast.Call) for spec in variants.args)
        combinations = [
            tuple(map(ast.literal_eval, spec.args))
            for spec in variants.args
            if isinstance(spec, ast.Call)
        ]
        assert set(combinations) == flags and len(combinations) == len(flags)
    scan_kernel = class_source("solver/hybrid_dat/scan/kernel", "ScanGeometryKernel")
    (scan_variants,) = (
        d for d in decorator_calls(scan_kernel) if ast.unparse(d.func) == "variants"
    )
    assert all(isinstance(node, ast.Call) for node in scan_variants.args)
    scans = [
        tuple(map(ast.literal_eval, node.args))
        for node in scan_variants.args
        if isinstance(node, ast.Call)
    ]
    assert len(scans) == len(flags) + 1
    assert set(scans) == {(0, *args) for args in flags} | {(1, False, False, False)}
    for options in sorted(flags):
        yield "geometry-kernel", *options
    runtime = source("execution/runtime_dat")
    for module in (runtime, source("interactions/contact/runtime")):
        assert "w.model.contact_geometry" in map(
            ast.unparse, nodes(module, ast.Attribute)
        )
    (scan,) = (
        n
        for n in nodes(runtime, ast.GeneratorExp)
        if isinstance(n.elt, ast.Call)
        and ast.unparse(n.elt.func) == "detection.bind"
        and isinstance(n.elt.args[0], ast.Call)
        and ast.unparse(n.elt.args[0].func) == "dat_kernels().scan.kernel.scan_geometry"
    )
    (it,) = scan.generators
    assert not it.ifs and ast.unparse(it.iter) == "scan_kinds", "VT/EE scan binding"
    assert isinstance(scan.elt, ast.Call) and isinstance(scan.elt.args[0], ast.Call)
    assert ast.unparse(it.target) == ast.unparse(scan.elt.args[0].args[0]) == "kind"
    (kinds,) = (
        n.value
        for n in nodes(runtime, ast.Assign)
        if ast.unparse(n.targets[0]) == "scan_kinds"
    )
    assert ast.unparse(kinds) == "tuple((kind for kind, _, _ in w.tree_specs))"
    for kind, handler in enumerate(("closest_triangle", "edge_st")):
        assert handler in calls(
            branch(
                source("core/geometry/simplex/common", "pair_geometry"),
                "kind == 0",
                not kind,
            )
        )
        yield "feature", kind, handler


def contacts() -> Iterator[tuple[object, ...]]:
    inventory()
    constants = {
        target_name(n.targets[0]): n.value
        for n in source("core/layout/primitive").body
        if isinstance(n, ast.Assign)
    }
    round_nodes = constants["ROUND_PRIMITIVES"]
    assert isinstance(round_nodes, ast.Tuple)
    rounds = {literal_string(node) for node in round_nodes.elts}
    abi = constants["SHAPE_KINDS"]
    assert isinstance(abi, ast.Dict)
    ids: dict[str, int] = {}
    for key, value in zip(abi.keys, abi.values, strict=True):
        assert isinstance(key, ast.Attribute)
        number = ast.literal_eval(value)
        assert isinstance(number, int)
        ids[key.attr.lower()] = number
    assert set(ids) == {"sphere", "capsule", "cylinder", "box"}
    assert rounds == {"sphere", "capsule"}
    yield from features()
    distances = tuple(geometry(ids.copy()))
    assert Counter(row[1:5] for row in distances) == Counter(
        product(
            (6, 12), (*ids, "convex"), (*ids, "convex", *SIMPLEX), ("raw", "canonical")
        )
    )
    yield from distances
    settings = source("execution/settings", "validate_solver_configuration")
    assert {"MeshBudget.requires_local_grid_contact", "requires_section_lp"} <= set(
        calls(settings)
    )
    # Resolving per-world defaults must preserve the requested body model.
    binding = source("execution/settings", "world_settings")
    assert not {"affine_bodies", "joint_dat", "point_dat"} & {
        k.arg for k in nodes(binding, ast.keyword)
    }
    policy = source("core/budget", "MeshBudget.requires_local_grid_contact")
    assert "model.collision_surfaces" in calls(policy)
    joint = source("solver/hybrid_dat/joint_dat", "JointBlockStep.__init__")
    tests = [
        n.test
        for n in nodes(joint, ast.If)
        if any(isinstance(s, ast.Raise) for s in n.body)
    ]
    (mixed,) = (
        n.value
        for n in nodes(joint, ast.Assign)
        if ast.unparse(n.targets[0]) == "self.candidate_rows"
    )
    (spatial,) = (
        n.value
        for n in nodes(joint, ast.Assign)
        if ast.unparse(n.targets[0]) == "spatial"
    )
    assert isinstance(spatial, ast.BoolOp) and isinstance(spatial.op, ast.And)
    assert "mesh_contacts" in set(map(ast.unparse, spatial.values))
    assert "not spatial" in ast.unparse(mixed)
    exclusion = source("api/world", "World._needs_pair_search")
    assert any(
        ast.unparse(n) == "not joint.collide_connected"
        for n in nodes(exclusion, ast.UnaryOp)
    )
    route = source("solver/hybrid_dat/joint_dat", "JointBlockStep.rows_kernel")
    assert (
        ast.unparse(branch(route, "self.candidate_rows"))
        == "return self._call_candidates"
    )
    restrictions = {
        ast.unparse(n.left): n.comparators[0]
        for test in [*tests, mixed]
        for n in nodes(test, ast.Compare)
        if isinstance(n.ops[0], ast.NotIn)
    }
    nonround = source("core/layout/body_model", "BodyModel.has_nonround_geometry")
    last = nonround.body[-1]
    assert isinstance(last, ast.Return) and last.value is not None
    assert ast.unparse(last.value) == (
        "bool(self.convex_parts or len(self.collision_surface) or "
        "any((shape.kind not in ROUND_PRIMITIVES for shape in self.primitives)))"
    )
    for module, path in (
        ("execution/scheduler/execution", "_round_rigid"),
        ("solver/hybrid_dat/analytic", "motion_shapes"),
        ("execution/dual_state_step", "TrialLineSearchAlgo.unsupported_reason"),
    ):
        assert any(
            n.attr == "has_nonround_geometry"
            for n in nodes(source(module, path), ast.Attribute)
        )
    modes = ast.literal_eval(restrictions["b.mode"])
    assert set(modes) == {"static", "dynamic", "kinematic"}
    assert ast.unparse(restrictions["j.kind"]) == "JOINT_ROWS"
    (joints,) = (
        ast.literal_eval(n.value)
        for n in source("solver/hybrid_dat/joint_dat").body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "JOINT_ROWS"
    )
    assert joints == {
        "ball": (6, 6),
        "revolute": (12, 12),
        "fixed": (24, 24),
        "prismatic": (22, 42),
    }
    assert any(
        "all((b.mode == 'static' for b in model.bodies))" in ast.unparse(n)
        for n in tests
    )
    assert {"model.soft_vertex_count", "body.has_nonround_geometry"} <= {
        ast.unparse(a) for a in nodes(mixed, ast.Attribute)
    }
    flow = source("domains/fluid/stflip", "FlowKernels.bind_solid")
    assert "self.bind_solid" in calls(
        source("domains/fluid/stflip", "FlowKernels.__init__")
    )
    assert {"_boundary_mesh", "_fixed_wall"} <= set(calls(flow))
    assert "FluidCoupling" in calls(source("api/domain_bindings", "bind_world"))
    assert "_primitive_surface" in calls(
        source("core/geometry/surfaces", "body_surfaces")
    )
    assert "body_surfaces" in calls(source("domains/fluid/stflip", "_fixed_wall"))
    wall = source("domains/fluid/stflip", "_boundary_mesh")
    assert "particle_shells" in calls(wall)
    assert not {"_primitive_surface", "gpu.host_array", "gpu.tensor"} & set(
        calls(wall) + calls(flow)
    )
    shared = source("api/_compile", "shared_mpm")
    rejects(shared, "obj.settings is not None and obj.settings != settings")
    rejects(
        source("api/scene", "SceneCfg.to_model"),
        "any(f.settings != fluid.settings for f in flows)",
    )
    assert not {"numpy", "host_array"} & set(
        calls(source("domains/fluid/stflip", "particle_shells"))
    )
    point = source("execution/dual_state_step", "DualStateSolve._bind_transitions")
    rejects(point, "not w.model.soft_vertex_count or (moving and (not joint_dat))")
    rejects(
        point,
        "(w.model.analytic_collision and not joint_dat) or (w.model.data.dat_group is not None and w.model.mpm is None)",
    )

    shapes = SHAPES
    motions = ("dynamic", "kinematic", "static")
    for a, b, m, n, j, collide in product(
        shapes, shapes, motions, motions, joints, BITS
    ):
        ok = j in joints
        ok &= {m, n} <= set(modes) and (m, n) != ("static", "static")
        route = (
            "mesh" if a == b == "mesh" else "primitive" if {a, b} <= rounds else "mixed"
        )
        if not collide and a == b == "mesh":
            route = "scalar"
        yield "joint", a, m, b, n, j, collide, route if ok else "prescribed"

    endpoints = (
        "shell",
        "tet",
        "rod",
        "particles",
        "fluid",
        "plane",
        *(f"{g}-{m}" for g, m in product(shapes, motions)),
    )
    pairs = {(a, b): profile(a, b, rounds) for a, b in product(endpoints, repeat=2)}
    for a, b in combinations_with_replacement(endpoints, 2):
        assert pairs[a, b] == pairs[b, a], (a, b)
        yield "contact", a, b, pairs[a, b]
    shared = branch(
        source("api/model", "Model.collision_surfaces"),
        "m is not None and not m.fem_count and not self.bodies",
    )
    assert (
        ast.unparse(shared)
        == "return (self.surface_triangles[:0], self.surface_edges[:0])"
    )
    assert pairs["particles", "particles"] == "shared-grid"


def profile(left: str, right: str, rounds: set[str]) -> str:
    soft = {"shell", "tet", "rod"}
    grid = {"particles"}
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
    stages = ["rod.assemble", "solver.pcg.solve", "solver.mpm_assembly.finish_solve"]
    assert [n for n in calls(direction) if n in stages] == stages
    assert "solver.pcg.solve" in [
        ast.unparse(n.value.func)
        for n in direction.body
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
    ]
    assert "rod.assemble" in calls(branch(direction, "rod is not None"))
    assert "solver.mpm_assembly.finish_solve" in calls(
        branch(direction, "solver.mpm_assembly is not None")
    )
    for solid, fluid in ((True, True), (False, True), (True, False)):
        route = branch(frame, "solver is None", not solid)
        if solid:
            route = branch(route, "world.flow is None", not fluid)
        expected = (["advance_coupled"] if solid and fluid else []) + [
            "solver.advance" if solid else "world.flow.record_step"
        ]
        assert calls(route) == expected, (solid, fluid)
        yield "frame", solid, fluid, *expected
    dat = source("solver/hybrid_dat/__init__", "bind")
    for limits, hybrid in product(("none", "spatial", "scalar"), BITS):
        grid = branch(dat, "solver.grid_limits is not None")
        if limits == "none":
            result = branch(dat, "not coordinates") if not hybrid else dat
        else:
            result = branch(grid, "solver.grid_limits.spatial", limits == "spatial")
            if limits == "scalar":
                result = next(n for n in grid.body if isinstance(n, ast.Return))
        target = {
            "none": "bind_final_dual" if hybrid else None,
            "spatial": "bind_mixed_dat",
            "scalar": "dict",
        }[limits]
        if limits == "scalar":
            assert isinstance(result, ast.Return)
            assert isinstance(result.value, ast.Name)
            report = next(
                n
                for n in grid.body
                if isinstance(n, ast.FunctionDef) and n.name == result.value.id
            )
            output = report.body[-1]
            assert isinstance(output, ast.Return) and isinstance(output.value, ast.Dict)
            assert all(k is not None for k in output.value.keys)
            assert "dat_solver" in [
                ast.literal_eval(k) for k in output.value.keys if k is not None
            ]
        else:
            assert target in calls(result) if target else not calls(result), (
                limits,
                hybrid,
            )
        yield "DAT", limits, hybrid, target


def coupling():
    assert calls(source(MATERIALS, "advance_coupled").body[-1]) == [
        "flow.apply_feedback"
    ]
    iteration = source(MATERIALS, "advance_coupled.iteration")
    for managed, retry, rod in product(BITS, repeat=3):
        ops = calls(branch(iteration, "retry", retry))
        expected = ["flow.checkpoint.restore", "flow.apply_feedback"] if retry else []
        assert calls(iteration) == [
            "flow.checkpoint.restore",
            "flow.apply_feedback",
            "solve",
            "flow.record_step",
        ]
        ops.extend(calls(branch(iteration, "managed", managed)))
        if managed:
            expected += ["flow.record_step"]
        else:
            pair = source("api/fluid", "STFLIP._replay_pair")
            ops.extend(calls(branch(pair, "self.rod is not None", rod)))
            ops.extend(calls(pair.body[-1]))
            expected += (
                ["self.rod.step", "self.note_rod_frame"]
                if rod
                else ["self.solid.launch"]
            )
            expected += ["self.handle.replay"]
        assert ops == expected, (managed, retry, rod)
        yield "coupling", managed, retry, rod, *ops
    capture = source(OUTER, "OuterSchedule._capture")
    for split, refresh in product(BITS, repeat=2):
        path = branch(capture, "branches is None", not split)
        if not split:
            assert (
                "solver.refresh_outer"
                in calls(branch(path, "not refresh_ahead", not refresh))
            ) == (not refresh)
        ops = calls(path)
        assert ops.count("_direction") == 1 and ("gpu.graph_switch" in ops) == split
        yield "capture", split, refresh, "_direction"


def resident():
    bind = source("api/domain_bindings", "bind_resident")
    assert calls(bind).count("solver.pcg.bind_resident") == 1
    assert isinstance(
        branch(bind, "rod is None and not op.data.is_mpm").body[0], ast.Return
    )
    compact = branch(
        source("solver/pcg/pcg_step", "PCGAlgo.__init__"),
        "data.is_mpm or sections is not None",
    )
    assert "self._bind_operator" in calls(compact)
    rejects(compact, "pcg_radius")
    for rod, mpm, dofs, radius in product(BITS, BITS, (6, 12), range(4)):
        for flag, test, field in (
            (rod, "rod is not None", "chain"),
            (mpm, "op.data.is_mpm", "fields"),
        ):
            assert (
                field in {n.arg for n in nodes(branch(bind, test, flag), ast.keyword)}
            ) == flag, field
        blocked = (rod or mpm) and radius
        yield (
            "resident",
            rod,
            mpm,
            dofs,
            radius,
            "rejected" if blocked else "compact" if rod or mpm else "BSR",
        )


def storage():
    def layouts(tree: ast.AST) -> Counter[tuple[str, str]]:
        return Counter(
            (ast.unparse(n.args[0]), attribute_name(n.args[1]))
            for n in nodes(tree, ast.Call)
            if ast.unparse(n.func) == "validate_layout"
        )

    assert layouts(source("api/device_run", "DeviceRunAlgo.__init__")) == Counter(
        (s, "CAPTURE") for s in ("loop", "recording")
    )
    batch = source(BUILD, "_validate_batch")
    required = {
        "WORLD": "world world.model.data world.contact_history world.plane_history",
        "SOLVER": "batch batch.integration batch.plane_data batch.local_data batch.local_data.plan "
        "owner.assembly.data owner.assembly.material owner.pcg.workspace owner.dat owner.dat.search_data "
        "owner.dat.iteration owner.dat.candidates",
    }
    fixed = Counter(
        (name, life) for life, names in required.items() for name in names.split()
    )
    optional = (
        "world.model.mpm",
        "batch.rigid_data",
        "batch.joint_data",
        "world.contact_sites",
    )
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
    scene = source("api/scene", "SceneCfg.to_model")
    for predicate in (
        "self.fem is not None and (self.cloth or self.solids)",
        "self.joints and not self.obstacles",
        "self.robot and (self.rods or self.obstacles)",
    ):
        rejects(scene, predicate)
    spans = source("api/model", "Model.material_slice")
    assert {
        ast.literal_eval(n.comparators[0])
        for n in nodes(spans, ast.Compare)
        if ast.unparse(n.left) == "material"
    } == {"body", "fem", "rod", "mpm"}
    layout = source("api/world", "World.bind_domains")
    assert sum(c.endswith(".sample_layout") for c in calls(layout)) == 1
    for module, method in (
        ("api/world", "World.sample_tensor"),
        ("execution/device_run", "RunRecordingAlgo.__init__"),
    ):
        consumer = source(module, method)
        assert any(n.attr == "motion_field" for n in nodes(consumer, ast.Attribute))
        assert not any(
            n.attr in ("nodes", "render", "x", "v")
            for n in nodes(consumer, ast.Attribute)
        )

    # Law parameters are independent of the packed layout. Check the Cartesian
    # product here before collapsing equivalent layouts for frame dispatch.
    rod = source("core/layout/cosserat", "CosseratMaterial")
    yields = {
        target_name(n.target)
        for n in rod.body
        if isinstance(n, ast.AnnAssign) and target_name(n.target).startswith("yield_")
    }
    assert "_properties" in calls(source("domains/fem/rod", "RodState.__init__"))
    packed = source("domains/fem/rod", "_properties")
    assert yields == {
        n.attr for n in nodes(packed, ast.Attribute) if n.attr.startswith("yield_")
    }
    assert yields == {"yield_strain", "yield_twist", "yield_curvature"}
    plastic = source("api/materials", "Plasticity")
    params = {
        target_name(n.target) for n in plastic.body if isinstance(n, ast.AnnAssign)
    }
    bound = branch(source(BUILD, "_bind_solver"), "law is not None")
    assert params == {
        n.attr for n in nodes(bound, ast.Attribute) if ast.unparse(n.value) == "law"
    }
    settings = source("execution/settings", "validate_solver_configuration")
    rejects(
        settings,
        "model.plasticity.fiber_yield is not None and len(model.data.tet_indices)",
    )
    rejects(
        settings,
        "model.plasticity.yield_stress is not None and not len(model.data.tet_indices)",
    )
    assert "j2_return" in calls(
        branch(
            source("solver/assembly/material_history/common", "plastic_metric"),
            "yield_stress > 0",
        )
    )
    assert "ShellMaterial" in map(
        ast.unparse, class_source("api/fiberic_fem", "FibericFEM").bases
    )
    for geometry, law, bend, rod_flags in product(
        ("shell", "fiberic_fem", "tet", "shell+tet"),
        ("elastic", "strain", "fiber_yield", "J2"),
        BITS,
        product(BITS, repeat=len(yields)),
    ):
        tet = "tet" in geometry
        blocked = (law == "J2" and (not tet or bend)) or (law == "fiber_yield" and tet)
        active = tuple(
            name for name, on in zip(sorted(yields), rod_flags, strict=True) if on
        )
        yield (
            "constitutive",
            geometry,
            law,
            bend,
            active,
            "rejected" if blocked else "assembled",
        )

    particles = source("domains/mpm/particles")
    laws = [
        n.name
        for n in particles.body
        if isinstance(n, ast.ClassDef) and "MPMMaterial" in map(ast.unparse, n.bases)
    ]
    (plastic,) = [
        n.value
        for n in particles.body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "PLASTIC_LAWS"
    ]
    (reduced,) = [
        n.value
        for n in particles.body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "REDUCED_LAWS"
    ]
    assert isinstance(reduced, (ast.Tuple, ast.List, ast.Set))
    assert isinstance(plastic, (ast.Tuple, ast.List, ast.Set))
    thin = set(map(ast.unparse, reduced.elts))
    assert thin == {"MPMPaper", "MPMRod"}
    assert (
        set(map(ast.unparse, plastic.elts))
        == set(laws) - thin
        == {"MPMSnow", "MPMSand", "MPMClay"}
    )
    for kernel in ("_scatter", "_gather", "_surface"):
        assert not {"labels", "fields", "skin"} & {
            n.attr
            for n in nodes(source("domains/mpm/mpm_apic/kernel", kernel), ast.Attribute)
        }
    rejects(
        source("domains/mpm/particles", "MPMSettings.__post_init__"),
        "self.implicit_boundary and self.particle_radius_ratio <= 0",
    )
    assert "self.settings.particle_radius_ratio > 0" in ast.unparse(
        source("domains/mpm/particles", "MPMAlgo.implicit_boundary")
    )
    names = ["MPMMaterial", *laws]
    for present, radius, implicit in product(
        product(BITS, repeat=len(names)), BITS, (None, False, True)
    ):
        active = tuple(name for name, on in zip(names, present, strict=True) if on)
        yield (
            "material",
            active,
            radius,
            implicit,
            "rejected" if implicit and not radius else "points",
        )


def topology(
    frames: dict[tuple[bool, bool], tuple[str, ...]],
) -> Iterator[tuple[object, ...]]:
    api = source("api/topology", "Topology")
    assert {
        n.name
        for n in api.body
        if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
    } == {"counts"}
    runtime = source("api/simulation", "Simulation.step")
    for frame in (
        runtime,
        source("api/rod", "CudaRod.step"),
        source("api/fluid", "STFLIP.step"),
        source(MATERIALS, "advance_frame"),
    ):
        assert not {c.split(".")[-1] for c in calls(frame)} & {
            "bind_contact_inputs",
            "bind_candidates",
            "solver_update",
            "binding_transaction",
            "rebuild_solver",
        }
        reads = [c for c in calls(frame) if c.endswith((".numpy", ".item"))]
        assert reads == (
            ["self.execution.batch_status.numpy"] if frame is runtime else []
        )
    assert "advance" in calls(source("core/geometry/accd/common", "point_triangle"))
    assert {"project_pair", "triangle_projection", "segment_projection"} <= set(
        calls(source("solver/hybrid_dat/scan/common", "prepare_geometry"))
    )
    assert "spin" in calls(
        source(
            "interactions/fluid_solid/coupling_ops/kernel",
            "ParticleFeedbackKernel.kernel",
        )
    )
    (counts,) = nodes(source("api/model", "Model.topology"), ast.Dict)
    assert all(key is not None for key in counts.keys)
    domains = tuple(ast.literal_eval(key) for key in counts.keys if key is not None)
    assert domains == ("fem", "rod", "mpm", "fluid", "body", "joint", "plane")
    # Inspect each independent feedback launch. An elif here silently drops a second material.
    feedback = source(
        "interactions/fluid_solid/__init__", "FluidCoupling._bind_feedback"
    )
    responses = {}
    for n in feedback.body:
        if isinstance(n, ast.If):
            responses[ast.unparse(n.test)] = {
                a.attr
                for a in nodes(n, ast.Attribute)
                if ast.unparse(a.value) == "kernels"
            }
    assert responses == {
        "world.rod is not None": set(),
        "m is not None and boundary.shell_count": {"particle_feedback"},
        "fem.stop > fem.start": {"feedback"},
        "boundary.affine is not None": {"affine", "rigid"},
    }
    assert "world.model.material_slice" in calls(feedback)
    assert {"Field.particle_mass", "Field.particle_flags"} <= {
        ast.unparse(a)
        for a in nodes(branch(feedback, "fem.stop > fem.start"), ast.Attribute)
    }
    delivery = source("domains/fluid/stflip", "FlowKernels.apply_feedback")
    assert (
        calls(branch(feedback, "world.rod is not None")).count(
            "world.rod.bind_feedback"
        )
        == 1
    )
    assert "launch" in calls(delivery)
    assert "fem_kernels().rod.kernel.feedback" in {
        ast.unparse(a)
        for a in nodes(
            source("domains/fem/rod", "RodState.bind_feedback"), ast.Attribute
        )
    }
    alloc = source("domains/fluid/stflip", "FlowKernels.allocate_grid")
    tests = {
        ast.unparse(n.targets[0]): ast.unparse(n.value.test)
        for n in nodes(alloc, ast.Assign)
        if isinstance(n.value, ast.IfExp)
    }
    assert (
        tests["self.guess"] == "s.coupling_iterations > 1"
        and tests["self.centroid"] == "s.conservative"
    )
    assert "gpu.zeros" in calls(
        branch(alloc, "s.coupling_tolerance and self.guess is not None")
    )
    assert "StepCheckpoint" in calls(
        branch(
            source("api/domain_bindings", "bind_checkpoint"), "flow.guess is not None"
        )
    )
    guards = set(
        map(
            ast.unparse,
            nodes(
                source("domains/fluid/stflip", "STFLIPSettings.validate"), ast.BoolOp
            ),
        )
    )
    assert {
        "self.conservative and (simulation is None or self.air_density)",
        "simulation is None and self.coupling_iterations > 1",
    } <= guards

    stages = source("domains/fluid/stflip", "FlowKernels._launches")
    coupled: dict[str, set[str]] = {}
    for n in stages.body:
        if isinstance(n, ast.If):
            coupled.setdefault(ast.unparse(n.test), set()).update(
                a.attr
                for a in nodes(n, ast.Attribute)
                if ast.unparse(a.value) == "coupling"
            )
    modes = [("off", False), *product(("single", "fixed", "adaptive"), BITS)]
    for fem, rod, mpm, (mode, conservative), body, joint, plane in product(
        ("", "shell", "tet", "shell+tet"),
        BITS,
        ("", "points"),
        modes,
        ("", "mesh", "analytic", "both"),
        BITS,
        BITS,
    ):
        fluid = mode != "off"
        scene = (fem, rod, mpm, mode, body, joint, plane, conservative)
        solid = bool(fem or rod or mpm or body)
        if joint and not body or not solid and (mode != "single" or conservative):
            yield "scene", *scene, "unavailable"
            continue
        route = frames[solid, fluid]
        if solid and fluid:
            assert "advance_coupled" in route, scene
            required: set[str] = set()
            if mode != "single":
                required.add("relax")
            if mode == "adaptive":
                required.add("control")
            if conservative:
                required.update(("centroid", "balance"))
            actual: set[str] = set()
            for enabled, field in (
                (mode in ("fixed", "adaptive"), "guess"),
                (mode == "adaptive", "iteration"),
                (conservative, "centroid"),
            ):
                if enabled:
                    actual.update(coupled[f"self.{field} is not None"])
            assert required == actual, scene
        yield "scene", *scene, *route


def audit() -> Iterator[tuple[object, ...]]:
    for check in (materials, coupling, storage, resident):
        yield from check()
    distances: dict[tuple[int, str, str], str] = {}
    for row in contacts():
        if row[0] == "distance" and row[4] == "raw":
            dofs, shape, feature, route = row[1], row[2], row[3], row[5]
            assert isinstance(dofs, int) and isinstance(shape, str)
            assert isinstance(feature, str) and isinstance(route, str)
            distances[dofs, shape, feature] = route
        yield row
    for dofs, shape, feature in product((6, 12), SHAPES[1:], SIMPLEX):
        yield "shape-sweep", dofs, shape, feature, distances[dofs, shape, feature]
    frames: dict[tuple[bool, bool], tuple[str, ...]] = {}
    for row in schedule():
        if row[0] == "frame":
            solid, fluid = row[1], row[2]
            assert isinstance(solid, bool) and isinstance(fluid, bool)
            assert all(isinstance(value, str) for value in row[3:])
            frames[solid, fluid] = tuple(
                value for value in row[3:] if isinstance(value, str)
            )
        yield row
    yield from topology(frames)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Static contracts require assertions enabled")
    rows = audit()
    if "--types" in sys.argv:
        subprocess.run(
            [sys.executable, "-m", "mypy", "--config-file", "tests/typing/mypy.ini"],
            check=True,
        )
    if "--csv" in sys.argv:
        writer = csv.writer(sys.stdout)
        writer.writerow(("family", "case_and_result"))
        writer.writerows((name, " | ".join(map(str, fields))) for name, *fields in rows)
    else:
        print("Static contracts", dict(Counter(row[0] for row in rows)))
