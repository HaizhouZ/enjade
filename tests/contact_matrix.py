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
        ("modeling", "SceneCfg", "robot planes cloth fem rods mpm fluids obstacles joints contact name"),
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


def geometry(table, ids):
    # Read the shape codes compared by each CuTe selector, independently of host admission.
    assert set(ids.values()) == set(range(4))
    ids["convex"] = 4
    for dofs in (6, 12):
        fn = source("contact/geometry", "pair_distance")
        if dofs == 12:
            assert "affine_distance" in calls(branch(fn, "state.pose.shape[2] == 12"))
            fn = source("contact/affine_geometry", "pair_distance")
        else:
            fn = branch(fn, "state.pose.shape[2] == 12", False)
        selector = branch(fn, "a_id >= 0")
        assert "valid" in {ast.unparse(n.test) for n in nodes(fn, ast.If)}
        codes = {side: {ast.literal_eval(n.comparators[0]) for n in nodes(selector, ast.Compare)
                        if ast.unparse(n.left) == f"Shapes[{side}_id, 0]" and isinstance(n.ops[0], ast.Eq)}
                 for side in "ab"}
        if dofs == 6:
            cylinder = branch(selector, f"Shapes[a_id, 0] == {ids['cylinder']} and b_id < 0")
            cond, = nodes(cylinder, ast.IfExp)
            assert ast.unparse(cond.test) == "feature is None"
            assert ast.unparse(cond.body) == "-1 - b_id >= Triangles.shape[0]"
            assert ast.unparse(cond.orelse) == "feature[2] < 0"
        for a, b, canonical in product(ids, (*ids, "point", "triangle"), BITS):
            role = {"point": "particles", "triangle": "triangles"}.get(b, "joint")
            allowed = a in table[role] and (b not in ids or b in table["joint"])
            actual = ids[a] in codes["a"] and (a != "cylinder" or b == "point")
            actual &= b not in ids or ids[b] in codes["b"]
            assert actual == (allowed and not (dofs == 12 and a == "cylinder")), (dofs, a, b)
            yield "distance", dofs, a, b, "canonical" if canonical else "raw", "supported" if actual else "unsupported"


def features():
    world = source("solver/world", "World")
    loop, = (n for n in nodes(world, ast.For) if ast.unparse(n.target) == "(kind, primitives)")
    assert ast.unparse(loop.iter) == "enumerate((triangles, edges[:, 2:]))", "VT/EE tree order"
    append, = (n for n in nodes(loop, ast.Call) if ast.unparse(n.func) == "self.tree_specs.append")
    assert ast.unparse(append.args[0].elts[0]) == "kind", "tree feature index"
    runtime = source("contact/runtime_dat")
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
    table = ast.literal_eval(constants["DAT_PRIMITIVES"])
    abi = constants["SHAPE_KINDS"]
    ids = {k.attr.lower(): ast.literal_eval(v) for k, v in zip(abi.keys, abi.values, strict=True)}
    assert set(ids) == {"sphere", "capsule", "cylinder", "box"}
    assert set(table) == {"particles", "triangles", "joint"} and all(set(v) <= ids.keys() for v in table.values())
    yield from features()
    yield from geometry(table, ids.copy())
    settings = source("solver/settings", "validate_solver_configuration")
    grid = branch(settings, "model.contact.self_contact and model.analytic_collision")
    rejects(grid, "body.convex_parts or invalid")
    assert any(ast.unparse(n) == "DAT_PRIMITIVES[surface]" for n in nodes(grid, ast.Subscript))
    assert any(ast.unparse(n) == "'particles' if model.mpm.particle_contacts else 'triangles'"
               for n in nodes(grid, ast.IfExp))
    assert "MeshBudget.requires_local_grid_contact" in calls(settings)
    policy = source("solver/_schedule/policy", "MeshBudget.requires_local_grid_contact")
    assert "model.collision_surfaces" in calls(policy)
    joint = source("model/joint_dat", "JointBlockStep.__init__")
    tests = [n.test for n in nodes(joint, ast.If) if any(isinstance(s, ast.Raise) for s in n.body)]
    mixed, = (n.value for n in nodes(joint, ast.Assign) if ast.unparse(n.targets[0]) == "self.mixed")
    assert ast.unparse(mixed).startswith("analytic and ")
    route = source("model/joint_dat", "JointBlockStep.rows_kernel")
    assert ast.unparse(branch(route, "self.mixed")) == "return self._call_mixed"
    restrictions = {ast.unparse(n.left): n.comparators[0] for test in [*tests, mixed] for n in nodes(test, ast.Compare)
                    if isinstance(n.ops[0], ast.NotIn)}
    assert ast.unparse(restrictions["shape.kind"]) == "DAT_PRIMITIVES['joint']"
    modes, joints = (ast.literal_eval(restrictions[k]) for k in ("b.mode", "j.kind"))
    assert set(modes) == {"static", "dynamic"} and set(joints) == {"revolute", "prismatic"}, (modes, joints)
    assert any("not any((b.mode == 'dynamic' for b in model.bodies))" in ast.unparse(n) for n in tests)
    assert {"model.soft_vertex_count", "body.convex_parts", "body.collision_surface"} <= {
        ast.unparse(a) for a in nodes(mixed, ast.Attribute)}
    flow = source("solver/stflip", "_FlowKernels._bind_solid")
    rejects(flow, "model.analytic_collision")
    rejects(flow, "m.particle_contacts or (not self._bound and s.coupling_iterations != 1)")
    rejects(branch(flow, "any(b.mode == 'dynamic' for b in model.bodies)"), "w.body_dofs != 12")
    model = source("model/modeling", "SceneCfg._materials")
    rejects(model, "self.planes")
    rejects(model, "self.fluids and surface is None")
    rejects(source("model/modeling", "SceneCfg._shared_mpm"), "(points or self.fluids) and len(points) != len(specs)")
    point = source("solver/dual_state_step", "DualStateSolve._bind_transitions")
    rejects(point, "not w.model.soft_vertex_count or (moving and (not joint_dat))")
    rejects(point, "(w.model.analytic_collision and not joint_dat) or (w.model.data.dat_group is not None and w.model.mpm is None)")

    shapes = ("mesh", "convex", "sphere", "capsule", "box", "cylinder")
    motions = ("dynamic", "kinematic", "static")
    for a, b, m, n, j in product(shapes, shapes, motions, motions, ("fixed", "ball", "revolute", "prismatic")):
        ok = j in joints
        ok &= {m, n} <= set(modes) and "dynamic" in (m, n)
        route = "mesh" if a == b == "mesh" else "primitive" if {a, b} <= set(table["joint"]) else "mixed"
        yield "joint", a, m, b, n, j, route if ok else "rejected"

    endpoints = ("shell", "tet", "rod", "skin", "particles", "fluid", "plane",
                 *(f"{g}-{m}" for g, m in product(shapes, motions)))
    pairs = {(a, b): profile(a, b, table) for a, b in product(endpoints, repeat=2)}
    for a, b in combinations_with_replacement(endpoints, 2):
        assert pairs[a, b] == pairs[b, a], (a, b)
        yield "contact", a, b, pairs[a, b]


def profile(left, right, table):
    soft = {"shell", "tet", "rod"}
    grid = {"skin", "particles"}
    kinds = {left, right}
    shapes = {s.split("-")[0] for s in kinds if "-" in s}
    modes = {s.split("-")[1] for s in kinds if "-" in s}
    analytic = shapes - {"mesh"}
    if not kinds.intersection((*soft, *grid, "fluid")) and "dynamic" not in modes:
        return "prescribed"
    if kinds == grid:
        return "reject:Provide a closed surface for every MPM object"
    if "fluid" in kinds:
        if "plane" in kinds:
            return "reject:ST-FLIP requires triangulated walls"
        if "particles" in kinds:
            return "reject:ST-FLIP requires a closed MPM surface"
        if analytic:
            return "reject:Expected a triangulated solid"
        return "shared-mac" if left == right else "partitioned"
    if kinds.intersection(grid):
        if analytic:
            if analytic <= set(table["particles" if "particles" in kinds else "triangles"]):
                return "grid-scalar"
            return "reject:Unsupported MPM contact geometry"
        if kinds == {"particles"}:
            return "shared-grid"
        if kinds == {"particles", "plane"}:
            return "grid-scalar"
        return "grid-mixed" if shapes or "plane" in kinds else "grid"
    if analytic:
        if "dynamic" in modes:
            if "kinematic" in modes:
                return "reject:kinematic body outside joint DAT"
            return "mixed" if kinds.intersection(soft) or shapes - set(table["joint"]) else "analytic"
        if "kinematic" not in modes:
            return "reject:Point DAT requires ungrouped mesh points"
    if "kinematic" in modes:
        if "dynamic" in modes:
            return "reject:kinematic body outside joint DAT"
        return "reject:Point DAT requires mesh points"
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
    for flags in product(BITS, repeat=5):
        if not any(flags):
            continue
        key = "+".join(k for k, v in zip(("fem", "rod", "mpm", "body", "fluid"), flags, strict=True) if v)
        solid, fluid = any(flags[:-1]), flags[-1]
        route = branch(frame, "solver is None", not solid)
        if solid:
            route = branch(route, "world.flow is None", not fluid)
        expected = (["advance_coupled"] if solid and fluid else []) + ["solver.advance" if solid else "world.flow._record"]
        assert calls(route) == expected, key
        yield "frame", key, *expected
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
    rejects(compact, "pcg_radius or (data.is_mpm and self.assembly.body_dofs != 6)")
    for rod, mpm, dofs, radius in product(BITS, BITS, (6, 12), range(4)):
        for flag, test, field in ((rod, "rod is not None", "chain"), (mpm, "op.data.is_mpm", "fields")):
            assert (field in {n.arg for n in nodes(branch(bind, test, flag), ast.keyword)}) == flag, field
        blocked = (rod or mpm) and radius or mpm and dofs != 6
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


def topology():
    apply = source("model/topology", "Topology._apply")
    plan = source("solver/world", "World._plan_topology")
    rejects(apply, "material not in ('mpm', 'fem', 'rod') or material not in counts")
    planners = {}
    for fn in (apply, plan):
        for table in nodes(fn, ast.Dict):
            if table.values and all(isinstance(v, ast.Attribute) for v in table.values):
                for key, value in zip(table.keys, table.values, strict=True):
                    domain = value.value.id.removesuffix("_cut")
                    pair = domain, ast.literal_eval(key)
                    assert pair not in planners, pair
                    planners[pair] = value.attr
                    if domain == "rod":
                        source("solver/rod", "RodState." + value.attr)
                    else:
                        source(f"model/{domain}_cut", value.attr)
    expected = {"rod": {"cut": "_plan_blade", "split": "_plan_cut", "fracture": "_plan_fracture"},
                "fem": {"cut": "plan_cut", "tear": "plan_tear", "fracture": "plan_fracture"},
                "mpm": {"cut": "plan_cut", "fracture": "plan_fracture"}}
    assert planners == {(k, op): v for k, ops in expected.items() for op, v in ops.items()}, planners
    for pair in product((*expected, "fluid", "body", "plane"), ("cut", "tear", "fracture", "split")):
        yield "topology", *pair, planners.get(pair, "unsupported")


def audit():
    for check in (coupling, storage, resident, contacts, schedule, topology):
        yield from check()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Static contracts require assertions enabled")
    rows = list(audit())
    if "--types" in sys.argv:
        subprocess.run([sys.executable, "-m", "mypy", "--config-file", "tests/typing/mypy.ini"], check=True)
    if "--csv" in sys.argv:
        writer = csv.writer(sys.stdout)
        writer.writerow(("family", "case_and_result"))
        writer.writerows((name, " | ".join(map(str, fields))) for name, *fields in rows)
    else:
        print("Static contracts", dict(Counter(row[0] for row in rows)))
