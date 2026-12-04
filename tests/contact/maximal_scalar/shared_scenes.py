"""Shared-simplex runs for G1 and the joint-free cloth sandwich."""

from contextlib import nullcontext

import argparse
import ctypes as C
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, vstack
from scipy.spatial.transform import Rotation

from run import ROOT, fr, ExperimentRecord
from franka_shared_simplex import DeviceSimplex, Input, P
import check_maximal_scalar_dat as oracle
from vertex_lab.common.fields import Field
from vertex_lab.aot.dispatch import programs

gpu = fr.gpu
BACKEND = ROOT / "build/checks/franka-adaptive951/adaptive.so"
AXIS_ASSEMBLY = ROOT / "build/checks/point-support/libmaximal_scene_rows.so"
WEIGHTED_BACKEND = ROOT / "build/checks/point-support/libmaximal_scalar_dat.so"
OWNER_BACKEND = ROOT / "build/checks/point-support/libbody_simplex.so"
ASSEMBLY = ROOT / "build/checks/maximal-scalar-native/libmaximal_scene_rows.so"
G1 = oracle.G1 / "g1-old-joint-penetration-619b-check/model.npz"
SANDWICH = ROOT / "build/checks/contact-depth-policy/drop-10kg/flat-original/model.npz"


def pointers(*buffers):
    return [b.data_ptr() for b in buffers]


def kernel(lib, name, types, args):
    launch = getattr(lib, name)
    launch.argtypes = [*types, P]

    def call():
        error = launch(*args, int(gpu.current_stream().cuda_stream))
        if error:
            raise RuntimeError(f"{name}: CUDA error {error}")

    return call


class Audit:
    def __init__(self):
        self.calls = self.limited = 0
        self.max_excess = self.max_objective = self.max_pos = 0.0
        self.fp64_objective = self.fp64_residual = 0.0
        self.min_floor = float("inf")

    def check(self, A, b, caps, solution, weights=None):
        if weights is None:
            weights = np.ones_like(caps)
        self.calls += 1
        limited = np.any(A @ caps > b)
        self.limited += int(limited)
        ref = oracle.solve(A, b, caps, weights) if limited else caps
        gap = abs(weights @ (ref - solution))
        excess = max(
            0.0,
            (A @ solution - b).max(initial=0),
            (solution - caps).max(),
            -solution.min(),
        )
        self.max_excess = max(self.max_excess, float(excess))
        self.max_objective = max(self.max_objective, float(gap))
        if gap > 1e-4 or excess > 2e-8:
            raise ValueError(
                f"LP check at acceptance {self.calls}: objective {gap}, residual {excess}"
            )


class SceneLP:
    def __init__(self, s, caps, factors, rows, contacts, coefficients, pairs, gamma, backend=BACKEND, assembly=ASSEMBLY, slots=2, owner_rows=False):
        self.lib = C.CDLL(str(assembly))
        self.ids = gpu.zeros((max(1, rows), slots), dtype="int32")
        self.val = gpu.zeros((max(1, rows), slots))
        self.bound = gpu.zeros((max(1, rows),))
        self.raw = gpu.zeros((9, max(1, rows)))
        self.rows = gpu.tensor(np.array([rows], np.int32))
        self.zero = gpu.zeros((1,), dtype="int32")
        self.unused = gpu.empty((9,))
        self.active = gpu.tensor(np.arange(max(1, contacts), dtype=np.int32))
        dat = s.dat
        hdr = dat.candidates.I.numpy()[0]
        count = (
            dat.candidates.I.data_ptr() + 4 * Field.candidate_count
            if contacts
            else self.zero.data_ptr()
        )
        q = Input(
            *pointers(
                self.raw,
                self.val,
                self.bound,
                caps,
                coefficients,
                self.ids,
                pairs,
                self.active,
            ),
            slots if owner_rows else max(1, rows),
            caps.shape[-1],
            self.rows.data_ptr(),
            count,
            0,
            0,
            gamma,
        )
        self.simplex = DeviceSimplex(
            backend,
            q,
            rows + 4 * contacts,
            self.unused,
            factors,
            s.integration.status,
            8e-7 * float(s.integration.scalars.numpy()[0, hdr[Field.length_scale]]),
        )
        self.buffers = (caps, factors, coefficients, pairs)


def partitioned_velocity_solve(lp, parents, owners):
    """Seed the rigid LP with disjoint joint subtrees on the unit velocity box."""
    n = lp.simplex.q.points
    body_count = n // 7
    groups = [[body] for body in range(body_count)]
    for parent, child in reversed(parents):
        left = next(group for group in groups if parent in group)
        right = next(group for group in groups if child in group)
        if len(left) + len(right) <= 5:
            left.extend(right)
            groups.remove(right)

    columns = np.full((len(groups), 35), -1, dtype=np.int32)
    owner = np.empty(n, dtype=np.int32)
    index = np.empty(n, dtype=np.int32)
    row_lists = [[] for _ in groups]
    for group_id, bodies in enumerate(groups):
        coordinates = (7 * np.array(bodies)[:, None] + np.arange(7)).ravel()
        columns[group_id, :len(coordinates)] = coordinates
        owner[coordinates] = group_id
        index[coordinates] = np.arange(len(coordinates))
    for joint_id, (parent, child) in enumerate(parents):
        group_id = owner[7 * parent]
        if group_id == owner[7 * child]:
            row_lists[group_id].extend(range(12 * joint_id, 12 * (joint_id + 1)))
    for i, body in enumerate(owners):
        start = 12 * len(parents) + 6 * i
        row_lists[owner[7 * body]].extend(range(start, start + 6))
    largest = max(len(rows) + 7 * len(bodies) for rows, bodies in zip(row_lists, groups))
    device = lp.simplex
    blocks = device.lib.partition_grid(n, lp.ids.shape[0], len(groups), largest)
    if blocks < 0:
        raise RuntimeError(f"CUDA partition occupancy query failed ({-blocks})")
    if not blocks:
        return device.solve

    offsets = np.cumsum([0, *map(len, row_lists)])
    layout = np.concatenate(([len(groups)], owner, index, columns.ravel(), offsets, *row_lists))
    lp.partition = gpu.tensor(layout.astype(np.int32))
    work, _, x, _, _, _, exchange = device.buffers
    args = [device.q, *pointers(work, x, exchange, lp.partition), *device.args[-4:], device.tolerance, blocks]
    return kernel(device.lib, "partitioned_live", [Input, *([P] * 8), C.c_double, C.c_int], args)


def bind_g1(sim, model, meta, audit, body_xyz=False, backend=None):
    s = sim.solvers[0]
    joint = s.joint_acceptance
    assert not joint.has_coverage and not model.contact.self_contact
    assert np.max(np.asarray(model.data.collision_thickness)) == 0
    parents, frames, supports, owners = [], [], [], []
    for j in meta["joints"]:
        assert j["kind"] == "revolute"
        parents.append([j["parent"], j["child"]])
        frame = []
        for side in ("parent", "child"):
            rot = Rotation.from_quat(np.roll(j[side + "_quaternion"], -1)).as_matrix()
            frame.extend([*j[side + "_position"], *rot[:, 2]])
        frames.append(frame)
    for i, body in enumerate(meta["bodies"]):
        for prim in body["primitives"]:
            assert prim["kind"] in ("capsule", "sphere")
            signs = (-1, 1) if prim["kind"] == "capsule" else (0,)
            for sign in signs:
                center = (
                    np.array(prim["translation"])
                    + sign * prim["size"][-1] * np.asarray(prim["rotation"])[:, 2]
                )
                supports.append([*center, prim["size"][0]])
                owners.append(i)
    n = len(model.bodies)
    common=body_xyz=="common"
    velocity=body_xyz=="velocity"
    dim=7 if velocity else 4 if common else 3 if body_xyz else 1
    count=dim*n
    caps = gpu.ones((count,))
    alpha = gpu.empty_like(caps)
    lp = SceneLP(
        s, caps, alpha, 12 * len(frames) + (6 if velocity else 1)*len(supports), 0, alpha, joint.Rows, 1.0,
        backend or (OWNER_BACKEND if velocity or common else WEIGHTED_BACKEND if body_xyz else BACKEND),
        AXIS_ASSEMBLY if body_xyz else ASSEMBLY, 8 if velocity else 4 if common else 2,
        owner_rows=velocity or common
    )
    lp.geometry = [
        gpu.tensor(np.array(x, dtype))
        for x, dtype in ((parents, "i"), (frames, "d"), (owners, "i"), (supports, "d"))
    ]
    p, f, owner, support = lp.geometry
    qa, qt = joint.rigid.anchor, joint.rigid.trial
    if velocity:
        lp.modes=gpu.tensor(np.zeros((n,4,3,3),dtype=np.float64))
        lp.caps_cost=gpu.ones((2*count+9,))
        lp.simplex.q.caps=lp.caps_cost.data_ptr()
        assemble=kernel(lp.lib,"assemble_velocity",
            [P,P,P,C.c_int,P,P,P,C.c_int,P,P,C.c_int,C.c_double,C.c_double,P,P,P],
            [*pointers(qa,qt,lp.modes),n,*pointers(s.integration.status,p,f),len(frames),
             *pointers(owner,support),len(supports),meta["contact"]["dat_gamma"],
             meta["contact"]["dat_bound_push"],*pointers(lp.ids,lp.val,lp.bound)])
        publish=kernel(lp.lib,"accept_velocity",[P,P,P,P,C.c_int,P],
            [*pointers(qa,qt,lp.modes,alpha),n,s.integration.status.data_ptr()])
    else:
        assemble = kernel(
            lp.lib,
            "revolute_ground_common" if common else "revolute_ground_xyz" if body_xyz else "revolute_ground",
            [P] * 4 + [C.c_int, P, P, C.c_int, C.c_double, C.c_double, P, P, P],
            [
                *pointers(qa, qt, p, f),
                len(frames),
                *pointers(owner, support),
                len(supports),
                meta["contact"]["dat_gamma"],
                meta["contact"]["dat_bound_push"],
                *pointers(lp.ids, lp.val, lp.bound),
            ],
        )
        publish = kernel(
            lp.lib,
            "apply_body_common" if common else "apply_body_xyz" if body_xyz else "apply_body",
            [P, P, P, C.c_int, P],
            [*pointers(qa, qt, alpha), n, s.integration.status.data_ptr()],
        )
    joint.call_path = lambda: None
    if body_xyz and not velocity:
        moments = []
        for body in meta["bodies"]:
            inertia=np.asarray(body["inertia"])
            moments.append(np.r_[body["mass"],(.5*inertia.trace()*np.eye(3)-inertia).ravel()])
        lp.moments=gpu.tensor(np.asarray(moments))
        lp.caps_cost=gpu.ones((2*count+9,))
        lp.weights=lp.caps_cost[count+9:]
        lp.simplex.q.caps=lp.caps_cost.data_ptr()
        cost=kernel(lp.lib, "body_progress_common" if common else "body_progress", [P,P,P,C.c_int,P],
                    [*pointers(qa,qt,lp.moments),n,lp.weights.data_ptr()])
        def prepare_xyz():
            cost()
            assemble()
        joint._call_primitive=prepare_xyz
    else:
        joint._call_primitive = assemble
    joint.solve = partitioned_velocity_solve(lp, parents, owners) if velocity else lp.simplex.solve

    def checked_publish():
        a, t, x = (
            qa.numpy()[0].astype(float),
            qt.numpy()[0].astype(float),
            alpha.numpy().astype(float),
        )
        if velocity:
            from velocity_reference import check_step
            check_step(a,t,x,lp,meta,audit,publish,qa)
            return
        H, h, gap = oracle.g1_ground(meta, a, t)
        J, j, polys = oracle.joint_rows(meta, a, t, 0.0001, 0.01)
        if common:
            from translation_rotation import g1_system, accepted
            A,b,expected_weight,_,_,_=g1_system(meta,a,t)
        else:
            if body_xyz:
                H,J=oracle.g1_world_rows(H,J,n)
            A=vstack((H,J)).tocsr()
            b=np.r_[h,j]
        limits = lp.bound.numpy().astype(float)
        ids = lp.ids.numpy()
        values = lp.val.numpy().astype(float)
        packed = coo_matrix(
            (values.ravel(), (np.repeat(np.arange(len(limits)), ids.shape[1]), ids.ravel())),
            shape=(len(limits), count),
        ).tocsr()
        caps = np.ones(count)
        weights = lp.weights.numpy().astype(float) if body_xyz else caps
        if body_xyz:
            np.testing.assert_allclose(weights,expected_weight if common else oracle.body_axis_weights(meta,t-a),rtol=3e-6,atol=1e-10)
        audit.check(packed, limits, caps, x, weights)
        # Compare assembly as well as optimality. The GPU groups each sign's
        # six coordinates; the oracle groups position and axis separately.
        nj = len(frames) * 12
        order = np.r_[
            np.arange(nj, len(limits)),
            np.arange(nj)
            .reshape(-1, 12)[:, [0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11]]
            .ravel(),
        ]
        np.testing.assert_allclose(
            packed[order].toarray(), A.toarray(), rtol=2e-7, atol=2e-15
        )
        np.testing.assert_allclose(limits[order], b, rtol=2e-7, atol=2e-15)
        full = oracle.solve(A, b, caps, weights) if np.any(A @ caps > b) else caps
        audit.fp64_objective = max(audit.fp64_objective, abs(float(weights @ (full - x))))
        audit.fp64_residual = max(
            audit.fp64_residual, float((A @ x - b).max(initial=0))
        )
        if audit.fp64_residual>=2e-8:
            k=int(np.argmax(A@x-b))
            raise ValueError(f"acceptance {audit.calls}, original row {k}, excess {audit.fp64_residual}, "
                             f"packed excess {float((packed[order]@x-limits[order])[k])}")
        if common:
            q=accepted(a,t,x)
            _,_,actual=oracle.joint_rows(meta,q,q,.0001,.01)
            assert max(np.max(abs(row[2])-before[-2]) for row,before in zip(actual,polys)) < 2e-8
            err=oracle.errors(actual,np.zeros(n))
        else:
            err=oracle.errors(polys, x.reshape(n,3) if body_xyz else x)
        audit.max_pos = max(audit.max_pos, err["position"])
        publish()
        audit.min_floor = min(
            audit.min_floor, float(gap(qa.numpy()[0].astype(float)).min())
        )

    joint.call_publish = checked_publish if audit else publish
    return lp


def bind_sandwich(sim, model, audit, factors=None):
    s = sim.solvers[0]
    dat = s.dat
    cand = dat.candidates
    header = cand.I.numpy()[0]
    assert not header[Field.rigid_dat_disabled] and not model.joints
    n = dat.integration.factors.shape[-1]
    group = header[Field.dat_group]
    owner = header[header[Field.vertex_body] : header[Field.vertex_body] + n]
    ids = np.where(
        owner >= 0, n + owner, header[group : group + n] if group else np.arange(n)
    ).astype("i")
    capacity = dat.search_data.capacity
    gamma = float(dat.integration.scalars.numpy()[0, header[Field.dat_gamma]])
    pairs = gpu.empty((capacity, 5), dtype="int32")
    lp = SceneLP(
        s,
        dat.iteration.Caps,
        dat.iteration.Next if factors is None else factors,
        0,
        capacity,
        cand.Coefficients,
        pairs,
        gamma,
    )
    lp.owner = gpu.tensor(ids)
    offset = int(header[Field.dat_candidates])
    remap = kernel(
        lp.lib,
        "remap_pairs",
        [P, P, C.c_int, P, P],
        [
            cand.I.data_ptr() + 4 * offset,
            lp.simplex.q.active_count,
            capacity,
            *pointers(lp.owner, pairs),
        ],
    )
    update = gpu.BoundLaunch(
        programs().contact.dat_refine.header,
        cand.I.as_cute(1),
        s.integration.status.as_cute(1),
        capacity,
    )

    def refine():
        update()
        remap()
        lp.simplex.solve()
        if audit:
            k = int(s.integration.status.numpy()[0, 0])
            raw = (
                cand.I[0, offset : offset + 5 * k].numpy().reshape(k, 5)
                if k
                else np.empty((0, 5), int)
            )
            v = (
                cand.Coefficients[0, :k].numpy().astype(float)
                if k
                else np.empty((0, 8))
            )
            caps = dat.iteration.Caps.numpy()[0].astype(float)
            ee = raw[:, 0] != 0
            e, h = np.where(ee[:, None] | (np.arange(4) < 3))
            a, b = np.where(ee[e], h // 2, 0), np.where(ee[e], 2 + h % 2, h + 1)
            rows = np.arange(len(h))
            A = coo_matrix(
                (
                    -np.r_[v[e, 4 + a], v[e, 4 + b]],
                    (np.tile(rows, 2), ids[np.r_[raw[e, 1 + a], raw[e, 1 + b]]]),
                ),
                shape=(len(rows), len(caps)),
            ).tocsr()
            audit.check(
                A, gamma * v[e, h], caps, dat.iteration.Next.numpy()[0].astype(float)
            )

    dat._refine = refine
    return lp


def run_scene(scene, out, check=False, direct=False, warm=False, warm_rebase=False, warm_resident=False, body_xyz=False, time_frames=False, profile_frame=None, save_dat_inputs=False, paired_dat=False, paired_velocity_against=None):
    out.mkdir(parents=True, exist_ok=False)
    g1 = scene == "g1"
    source = G1 if g1 else SANDWICH
    nframes, dt = (100, 0.02) if g1 else (200, 0.01)
    audit = Audit() if check else None
    sources = [__file__, source]
    pairing = None
    binding = nullcontext()
    library = BACKEND
    if body_xyz and g1:
        library=OWNER_BACKEND if body_xyz in ("common","velocity") else WEIGHTED_BACKEND
        sources.extend([library, AXIS_ASSEMBLY, Path(__file__).with_name("acceptance.cu"),
                        Path(__file__).with_name("translation_rotation.py")])
    if body_xyz=="velocity":
        sources.extend(Path(__file__).with_name(name) for name in ("abd_velocity.cuh","velocity.cuh","velocity_reference.py"))
        sources.append(Path(__file__).parent.parent/"franka_shared_simplex.cu")
        sources.append(Path(__file__).with_name("constraint_tableau.cuh" if g1 else "mesh_velocity_certificate.cuh"))
    if g1:
        sources.extend([Path(__file__).with_name("scene_rows.cu"), BACKEND, ASSEMBLY])
    else:
        from cartesian_points import CartesianPoints, LIBRARY, SOURCES
        from point_support import search_kernels
        library = LIBRARY.with_name("libcartesian_direct.so") if direct else LIBRARY
        if warm:
            library = LIBRARY.with_name("libcartesian_warm_rebase.so" if warm_rebase else "libcartesian_warm.so")
            if warm_resident:
                library = LIBRARY.with_name("libcartesian_warm_resident.so")
            sources.append(Path(__file__).with_name("cartesian_warm.cuh"))
        support="body_box_support" if body_xyz else "box_support"
        if body_xyz=="velocity":
            library=LIBRARY.with_name("libvelocity_mesh.so")
            sources.extend(Path(__file__).with_name(name) for name in ("velocity_mesh.py", "mesh_pair_selection.cuh"))
        elif body_xyz:
            library=LIBRARY.with_name("libbody_cartesian.so")
            sources.append(Path(__file__).with_name("scene_rows.cu"))
        if paired_dat:
            comparison_library = paired_velocity_against or LIBRARY.with_name("libcartesian_warm_resident.so")
            sources.extend([comparison_library, Path(__file__).with_name("mesh_paired_timing.py")])
        binding = search_kernels(library.parent, support)
        sources.extend([*SOURCES, library, Path(__file__).with_name("point_support.py"),
                        library.parent / (support + ".so")])
    with ExperimentRecord(out, sources) as rec:
        m = fr.Model.load(source)
        with binding:
            sim = fr.Simulation(
                [m],
                dt=dt,
                sweeps=20,
                gravity=(0, 0, -9.81),
                cache_capacity=4096 if g1 else 16384,
                solver_options=fr.SolverSettings(
                    inner=10,
                    linesearch=not g1,
                    joint_dat=g1,
                    dat_max_passes=8,
                    affine_bodies=True,
                ),
            )
        m.save(out / "model.npz")
        rec.case(scene + ("-velocity" if body_xyz=="velocity" else "-body-xyz" if body_xyz else "-uniform" if g1 else "-cartesian") + "-shared-simplex", sim, out / "model.npz")
        meta = json.loads(str(oracle.read(source)["metadata"]))
        if g1:
            lp = bind_g1(sim, m, meta, audit, body_xyz)
            if save_dat_inputs:
                joint = sim.solvers[0].joint_acceptance
                prepare = joint._call_primitive
                recorded_anchor, recorded_trial = [], []
                recorded_values, recorded_limits = [], []

                def record_dat_input():
                    recorded_anchor.append(joint.rigid.anchor.numpy()[0].copy())
                    recorded_trial.append(joint.rigid.trial.numpy()[0].copy())
                    prepare()
                    recorded_values.append(lp.val.numpy().copy())
                    recorded_limits.append(lp.bound.numpy().copy())

                joint._call_primitive = record_dat_input
        else:
            solver = sim.solvers[0]
            if body_xyz=="velocity":
                from velocity_mesh import VelocityMesh
                lp=VelocityMesh(solver,m,library)
                lp.output=out
                if paired_dat:
                    from mesh_paired_timing import PairedMeshTiming
                    comparison = VelocityMesh if paired_velocity_against else CartesianPoints
                    count = solver.dat.candidates.I[0, Field.candidate_count:Field.candidate_count+1]
                    pairing = PairedMeshTiming(comparison(solver, m, comparison_library), lp, count,
                                               verify_factors=bool(paired_velocity_against))
            else:
                lp = CartesianPoints(solver, m, library)
            expected = None
            warm_counts = [0, 0, 0]
            expected_body = None
            if body_xyz and audit:
                audit.body_publish_error = 0.
                audit.worst_body_stretch = 0.
            if audit:
                reference_offset = int(solver.dat.candidates.I.numpy()[0, Field.reference])
                ns = m.soft_vertex_count

            solve = pairing.solve if pairing else lp.solve

            def refine():
                nonlocal expected, expected_body
                solve()
                if audit:
                    g = solver.integration
                    reference = g.scalars[0, reference_offset:reference_offset + 3*ns].numpy().reshape(ns, 3)
                    delta = g.displacement.numpy()[0, :ns]
                    alpha = lp.alpha.numpy()[:3*ns].reshape(ns, 3)
                    expected = reference + (delta * alpha)
                    if body_xyz:
                        rigid=solver.body_transition.data
                        qa,qt=rigid.anchor.numpy()[0].astype(float),rigid.trial.numpy()[0].astype(float)
                        if body_xyz=="velocity":
                            expected_body=lp.expected_pose(lp.alpha.numpy()[3*ns:])
                        else:
                            factors=lp.alpha.numpy()[3*ns:].reshape(-1,3)
                            expected_body=qa+np.tile(factors,(1,4))*(qt-qa)
                    audit.calls += 1
                    if warm:
                        offset=lp.simplex.lib.warm_offset()//4
                        state=int(lp.simplex.buffers[0][offset+1:offset+2].numpy()[0])
                        warm_counts[state+1] += 1
                    limited, excess, gap = lp.audit(solver, None, audit.calls)
                    audit.limited += int(limited)
                    audit.max_excess = max(audit.max_excess, excess)
                    audit.max_objective = max(audit.max_objective, gap)
                lp.publish()
            solver.dat._refine = refine
            if audit:
                accept = solver.accept
                def checked_accept(reset):
                    accept(reset)
                    np.testing.assert_array_equal(solver.integration.anchor.numpy()[0, :ns], expected)
                    if body_xyz:
                        q=solver.body_transition.data.anchor.numpy()[0]
                        audit.body_publish_error=max(audit.body_publish_error,float(abs(q-expected_body).max()))
                        np.testing.assert_allclose(q,expected_body,rtol=2e-7,atol=3e-8)
                        sv=np.linalg.svd(q[:,3:].reshape(-1,3,3),compute_uv=False)
                        audit.worst_body_stretch=max(audit.worst_body_stretch,float(abs(sv-1).max()))
                solver.accept = checked_accept
        if not audit and not save_dat_inputs and not pairing:
            sim.enable_graph()
        world = sim.worlds[0]
        frames = [] if g1 else [world.positions().copy()]
        frame_ms = []
        if time_frames:
            stream = gpu.current_stream()
            stream.synchronize()
        for frame_index in range(nframes):
            if profile_frame==frame_index:
                from cuda.bindings import runtime as cuda
                gpu.current_stream().synchronize()
                assert not int(cuda.cudaProfilerStart()[0])
            if time_frames:
                start = perf_counter()
            try:
                sim.step()
            except RuntimeError as error:
                if body_xyz!="velocity":
                    raise
                raise RuntimeError(f"frame {len(frame_ms) if time_frames else len(frames)}, "
                                   f"simplex {lp.simplex.stats.numpy().tolist()}") from error
            if time_frames:
                stream.synchronize()
                frame_ms.append(1000 * (perf_counter() - start))
            if profile_frame==frame_index:
                gpu.current_stream().synchronize()
                assert not int(cuda.cudaProfilerStop()[0])
            frames.append(
                world.body_pose.numpy().copy() if g1 else world.positions().copy()
            )
        if pairing:
            pairing.finish(out, nframes)
        stats = lp.simplex.stats.numpy().tolist()
        assert stats[0] == 0 and stats[3] == 21 * nframes and stats[1] > 0, stats
        assert np.isfinite(frames).all()
        np.savez_compressed(
            out / ("poses.npz" if g1 else "trajectory.npz"),
            **{"poses" if g1 else "q": frames},
        )
        if save_dat_inputs:
            assert len(recorded_anchor) == stats[3]
            np.savez_compressed(out / "dat-inputs.npz", qa=recorded_anchor, qt=recorded_trial,
                                ids=lp.ids.numpy(), values=recorded_values, bounds=recorded_limits)
        checks = vars(audit).copy() if audit else {}
        if audit:
            assert audit.calls == stats[3] and audit.limited > 0
            if not g1:
                for key in ("min_floor", "max_pos", "fp64_objective", "fp64_residual"):
                    del checks[key]
        if check and warm:
            checks["warm_attempts_failed"], checks["warm_skipped"], checks["warm_successes"] = warm_counts
        result = dict(
            scene=scene,
            frames=nframes,
            dt=dt,
            shared_simplex=str(library),
            cuda_graph=not (check or save_dat_inputs or paired_dat),
            stats=stats,
            audit=checks,
        )
        if time_frames:
            (out / "frame-ms.json").write_text(json.dumps(frame_ms))
            result["mean_ms"] = float(np.mean(frame_ms))
        (out / "run.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)


def production_impact(args):
    """Exercise the public ABD solver without any archived DAT bindings."""
    from dataclasses import asdict
    import hashlib
    from vertex_lab.aot.dispatch import artifact_directory

    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    model = fr.Model.load(args.production_impact)
    g1 = args.scene == "g1"
    wuji = args.scene == "wuji"
    controller = None
    frames, dt = (100, 0.02) if g1 else (200, 0.01)
    if wuji:
        from vertex_lab.model.trajectory import RecordedJointTrajectory
        assert (len(model.bodies), len(model.joints), model.soft_vertex_count) == (21, 21, 158)
        commands = args.production_impact.with_name("trajectory.npz")
        with np.load(commands) as data:
            targets, dt = data["cmd"], float(data["dt"])
        assert targets.shape == (491, 21) and np.isclose(dt, .005)
        frames = len(targets) - 1
        # The stored model predates application of the stiff-64 drive gains.
        for i, joint in enumerate(model.joints):
            joint.kp = (2. if i else 18000.) * 64
            joint.kd = (.012 if i else 120.) * 24
        controller = RecordedJointTrajectory(targets)
    else:
        assert (len(model.bodies), len(model.joints)) == ((30, 29) if g1 else (2, 0))
    options = fr.SolverSettings(inner=args.inner, linesearch=not args.impact_no_linesearch, affine_bodies=True,
                                joint_dat=g1 or wuji, comparison=fr.SolverComparison(
                                    hybrid_joint_solver=args.g1_joint_solver, analytic_scalar_final=args.g1_scalar_final),
                                dat_max_passes=args.g1_passes, coarse_modes=args.coarse_modes,
                                hybrid_dat_coordinates="unit" if g1 else None, record_dat_stats=g1)
    worlds = 1 if args.worlds is None else args.worlds
    if worlds < 1:
        raise ValueError("worlds must be positive")
    sim = fr.Simulation([model] + [model.clone() for _ in range(worlds - 1)],
                        batch_execution="concurrent", dt=dt, sweeps=args.outer, gravity=(0, 0, -9.81),
                        cache_capacity=4096 if g1 else 32768 if wuji else 262144, solver_options=options)
    files = [args.production_impact, artifact_directory() / "manifest.json",
             artifact_directory("pcg_artifacts") / "manifest.json"]
    if wuji:
        files.append(commands)
        model.save(out / "servo.npz")
    info = dict(worlds=worlds, execution="concurrent", scene=args.scene, frames=frames, dt=dt, outer=args.outer, settings=asdict(options),
                hashes={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / "run.json").write_text(json.dumps(info, indent=2))
    world = sim.worlds[0]
    np.savez(out / "initial.npz", q=world.positions(), v=world.velocities())
    run = sim.capture_run(controller=controller, record=frames)
    from cuda.bindings import runtime as cu

    def checked(result):
        if int(result[0]):
            raise RuntimeError(result)
        return result[1] if len(result) > 1 else None

    stream = gpu.current_stream().cuda_stream
    begin, end = (checked(cu.cudaEventCreate()) for _ in range(2))
    if args.profile_impact:
        checked(cu.cudaProfilerStart())
    checked(cu.cudaEventRecord(begin, stream))
    run.launch(frames)
    checked(cu.cudaEventRecord(end, stream))
    status = run.result()
    if args.profile_impact:
        checked(cu.cudaProfilerStop())
    elapsed = checked(cu.cudaEventElapsedTime(begin, end))
    for event in (begin, end):
        checked(cu.cudaEventDestroy(event))
    timing = dict(gpu_ms=elapsed, world_steps_s=worlds * frames * 1000 / elapsed)
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    print(timing)
    (out / "status.json").write_text(json.dumps(status, indent=2))
    if status["error"] or status["completed"] != frames:
        raise RuntimeError(status)
    assert len(run.records) == worlds
    for index, rec in enumerate(run.records):
        q, pose = rec.positions.numpy(), rec.poses.numpy()
        name = f"trajectory-{index}.npz" if index else "trajectory.npz"
        np.savez(out / name, q=q, pose=pose)
        assert np.isfinite(q).all() and np.isfinite(pose).all()
    if g1:
        (out / "dat.json").write_text(json.dumps(sim.dat_report(0)))
    print(args.scene, status, q.shape, pose.shape)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("scene", choices=["g1", "sandwich", "wuji"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Check every published GPU solution against the same-input host LP",
    )
    parser.add_argument("--direct", action="store_true", help="Skip the Cartesian point solve and solve the constrained LP globally")
    parser.add_argument("--warm", action="store_true", help="Repair the certified zero-corner point basis with dual simplex")
    parser.add_argument("--warm-rebase", action="store_true", help="Also warm-start with a change of rigid bounds")
    parser.add_argument("--warm-resident", action="store_true", help="Use the higher-residency global solver")
    parser.add_argument("--worlds", type=int, help="Measure concurrent whole-frame sandwich throughput")
    parser.add_argument("--velocity-reference", type=Path, help="Audited position trajectory for the velocity multiworld comparison")
    parser.add_argument("--stagger", action="store_true", help="Offset each measured world by three frames")
    parser.add_argument("--full-trajectory", action="store_true", help="Time all 200 frames for each multiworld configuration")
    parser.add_argument("--body-xyz", action="store_true", help="Research world-row ABD acceptance on G1 or the sandwich")
    parser.add_argument("--velocity",action="store_true",help="Truncate existing translation, spin and affine strain components")
    parser.add_argument("--common-matrix",action="store_true",help="Compare independent translations with one ABD matrix factor")
    parser.add_argument("--save-dat-inputs", action="store_true", help="Record every G1 anchor and trial for paired DAT replay")
    parser.add_argument("--profile-frame",type=int,help="Bracket one zero-based frame with CUDA profiling calls")
    parser.add_argument("--paired-velocity-against", type=Path, help="Time and check factors against an earlier velocity mesh library")
    parser.add_argument("--paired-dat", action="store_true", help="Time both rigid LPs on each velocity sandwich input")
    parser.add_argument("--time-frames", action="store_true", help="Time each normal frame through stream completion, excluding trajectory readback")
    parser.add_argument("--rotation-reference",nargs="?",const="angular",choices=["angular","translation","scalar","prefer-translation","bounded-spin","velocity"],help="Run the isolated FP64 sandwich, choosing which rigid corrections are free")
    parser.add_argument("--angular-pulse",type=int,help="Use a signed one-based acceptance index. Positive enables rotation only there; negative disables rotation only there.")
    parser.add_argument("--vertex-plane", action="store_true", help="Keep each mesh vertex's own horizontal-ground bound in the FP64 sandwich")
    parser.add_argument("--g1-spatial-device",action="store_true",help="Check frozen spatial G1 LPs on the native shared simplex")
    parser.add_argument("--switch-frame",type=int,help="Swap translation and prefer-translation at the start of this one-based sandwich frame")
    parser.add_argument("--inner", type=int, default=10, help="PCG iterations per dynamics correction")
    parser.add_argument("--outer", type=int, default=20)
    parser.add_argument("--profile-impact", action="store_true", help="Bracket the production graph replay for Nsight Systems")
    parser.add_argument("--coarse-modes", type=int, default=0, help="Cloth Galerkin modes for production impact")
    parser.add_argument("--g1-scalar-final", action="store_true")
    parser.add_argument("--g1-passes", type=int, default=8)
    parser.add_argument("--g1-joint-solver", choices=("maximal_jacobi",), default="maximal_jacobi")
    parser.add_argument("--impact-no-linesearch", action="store_true", help="Match the G1 no-line-search reference")
    parser.add_argument("--production-impact", type=Path, help="Frozen model for public ABD impact replay")
    args = parser.parse_args()
    if (args.g1_scalar_final or args.g1_passes != 8) and (
        not args.production_impact or args.scene != "g1"
    ):
        parser.error("G1 DAT options require the G1 production impact entry")
    if args.production_impact:
        return production_impact(args)
    if args.scene == "wuji":
        parser.error("Wuji requires --production-impact")
    if args.paired_velocity_against:
        args.paired_velocity_against = args.paired_velocity_against.resolve(strict=True)
        args.paired_dat = True
    if args.paired_dat and (args.scene != "sandwich" or not args.velocity or args.audit or args.time_frames
                            or args.profile_frame is not None):
        parser.error("--paired-dat requires sandwich --velocity with independent timing")
    if args.save_dat_inputs and (args.scene != "g1" or args.time_frames):
        parser.error("--save-dat-inputs requires G1 with timing disabled")
    if args.velocity and (args.rotation_reference or args.g1_spatial_device or args.common_matrix or args.body_xyz):
        parser.error("Select one rigid motion formulation")
    if args.switch_frame is not None and (args.scene!="sandwich" or args.rotation_reference not in ("translation","prefer-translation") or not 1<=args.switch_frame<=200 or args.angular_pulse):
        parser.error("--switch-frame requires the translation or prefer-translation sandwich reference")
    if args.g1_spatial_device:
        if args.scene!="g1" or any((args.rotation_reference,args.time_frames,args.audit,args.direct,args.warm,args.worlds is not None,args.body_xyz,args.common_matrix,args.vertex_plane,args.angular_pulse,args.warm_rebase,args.warm_resident,args.stagger,args.full_trajectory)):
            parser.error("--g1-spatial-device takes g1 and --output")
        from spatial_rotation import frozen
        from spatial_device import compare
        args.output.mkdir(parents=True,exist_ok=False)
        model=json.loads(str(oracle.read(G1)["metadata"]))
        cases={}
        paths=sorted((oracle.G1/"g1-resident-595e-check").glob("f*-c*.npz"))
        assert paths
        with ExperimentRecord(args.output,[__file__,Path(__file__).with_name("spatial_rotation.py"),Path(__file__).with_name("spatial_device.py"),Path(__file__).parent.parent/"franka_shared_simplex.cu",OWNER_BACKEND.with_name("libspatial_simplex.so"),G1,*paths]):
            for path in paths:
                state=oracle.read(path)
                cases[path.stem]=frozen(model,state["qa"].astype(float),state["qt"].astype(float),device_compare=compare)
            (args.output/"device.json").write_text(json.dumps(cases,indent=2))
        return
    if args.vertex_plane and (not args.rotation_reference or args.scene!="sandwich"):
        parser.error("--vertex-plane requires a sandwich rotation reference")
    if args.angular_pulse is not None and (args.rotation_reference!="prefer-translation" or not 1<=abs(args.angular_pulse)<=4200):
        parser.error("--angular-pulse requires prefer-translation and a valid acceptance index")
    if args.rotation_reference:
        if any((args.audit,args.time_frames,args.body_xyz,args.common_matrix,args.warm,args.direct,args.worlds is not None,args.warm_rebase,args.warm_resident,args.stagger,args.full_trajectory)):
            parser.error("--rotation-reference takes only sandwich and --output")
        if args.scene=="g1":
            if args.rotation_reference not in ("angular","bounded-spin"):
                parser.error("G1 accepts angular or bounded-spin for this reference")
            from spatial_rotation import run_g1
            run_g1(args.output,args.rotation_reference=="bounded-spin")
            return
        from rotation_sandwich import run
        run(args.output,args.rotation_reference,args.angular_pulse,args.vertex_plane,args.switch_frame)
        return
    if args.time_frames and (args.audit or args.worlds is not None):
        parser.error("--time-frames requires a single natural GPU graph")
    if args.velocity:
        args.body_xyz="velocity"
    if args.common_matrix:
        args.body_xyz="common"
    if args.common_matrix and args.scene != "g1":
        parser.error("--common-matrix currently requires g1")
    if args.body_xyz and (args.direct or args.warm or (args.worlds is not None and not args.velocity)):
        parser.error("Select one body-coordinate experiment")
    if args.velocity_reference and (not args.velocity or args.worlds is None):
        parser.error("--velocity-reference requires --velocity and --worlds")
    if args.worlds is not None:
        if args.velocity and (not args.velocity_reference or args.warm_resident or args.paired_dat):
            parser.error("Velocity multiworld timing requires --velocity-reference with an audited trajectory")
        if args.scene != "sandwich" or not (args.warm_resident or args.velocity) or args.worlds < 1 or args.audit or args.direct:
            parser.error("--worlds needs sandwich --warm-resident and a positive world count")
        from multiworld_timing import measure
        if args.stagger and args.full_trajectory:
            parser.error("The 200-frame trajectory starts every world at frame zero")
        measure(args.worlds, args.stagger, args.output, args.full_trajectory, args.velocity_reference)
        return
    if args.stagger or args.full_trajectory:
        parser.error("Multiworld timing options require --worlds")
    if args.warm_resident:
        args.warm_rebase = True
    if args.warm_rebase and not args.warm:
        parser.error("--warm-rebase requires --warm")
    if args.warm and (args.scene != "sandwich" or args.direct):
        parser.error("--warm requires sandwich and excludes --direct")
    if args.direct and args.scene != "sandwich":
        parser.error("--direct requires the Cartesian sandwich scene")
    run_scene(args.scene, args.output, args.audit, args.direct, args.warm, args.warm_rebase, args.warm_resident, args.body_xyz, args.time_frames, args.profile_frame, args.save_dat_inputs, args.paired_dat, args.paired_velocity_against)


if __name__ == "__main__":
    main()
