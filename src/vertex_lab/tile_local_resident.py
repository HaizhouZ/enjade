"""One-block coupled RF/PCG solve using the retained material/contact algebra."""

# ruff: noqa: E741
import tilelang.language.common as T
from .fields import Field
from .precompute_math import sym_index
from .tile_compact_material import consume_record
from .tile_local_pcg import contact_action
from .tile_body_local import body_contact, body_plane, body_inertia
from .tile_body_math import block_precondition
from .tile_joint import joint_action_row
from .tile_local_rf import rf_seed_scalars, rf_seed_update_scalars, rf_update_scalars
from .tile_plane_store import plane_force
from .tile_types import (
    ElementState,
    GenericAccess,
    LocalSystem,
    WorldState,
    LocalContacts,
    MaterialTables,
    MaterialCatalog,
    MaterialHistory,
    PlaneContacts,
)


from vertex_lab.kernel_api import (
    make_resident_local as make_resident_local,
)


def resident_local_program(
    id_dtype, material_kinds, bodies=False, threads=256, material_parts=4, body_parts=64
):
    (
        n,
        worlds,
        ni,
        nf,
        cap,
        size,
        steps,
        soft_storage,
        body_storage,
        joint_storage,
        joint_entries,
        prepare_storage,
        plane_storage,
        body_ranges,
    ) = (
        T.dynamic(x)
        for x in (
            "n",
            "worlds",
            "ni",
            "nf",
            "cap",
            "size",
            "steps",
            "soft_storage",
            "body_storage",
            "joint_storage",
            "joint_entries",
            "prepare_storage",
            "plane_storage",
            "body_ranges",
        )
    )
    body_count = body_ranges - 1
    soft_n = size - 2 * body_count
    geo_counts = tuple(T.dynamic(f"geo{k}") for k in range(3))
    mat_counts = tuple(T.dynamic(f"mat{k}") for k in range(3))
    element_counts = tuple(T.dynamic(f"elements{k}") for k in range(3))
    soft_tile, body_tile, unit_tile = soft_storage, body_storage, threads
    units = soft_n + body_count

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        AllD: T.Tensor((worlds, 3 * n), "float32"),
        Q32: T.Tensor((n, worlds, 4), "float32"),
        ContactData: T.Tensor((worlds, T.dynamic("contact_fields"), cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        Geo0: T.Tensor((geo_counts[0], worlds, 4), "float32"),
        Mat0: T.Tensor((mat_counts[0], worlds, 4), "float32"),
        Mat0Tail: T.Tensor((mat_counts[0], worlds, 2), "float32"),
        Geo0Tail: T.Tensor((geo_counts[0], worlds), "float32"),
        Geo1: T.Tensor((geo_counts[1], worlds, 2), "float32"),
        Mat1: T.Tensor((mat_counts[1], worlds, 2), "float32"),
        Mat1Tail: T.Tensor((mat_counts[1], worlds, 1), "uint32"),
        Geo2: T.Tensor((geo_counts[2], worlds, 8), "float32"),
        Mat2: T.Tensor((mat_counts[2], worlds, 4), "float32"),
        Mat2Tail: T.Tensor((mat_counts[2], worlds, 2), "float32"),
        Geo2Tail: T.Tensor((geo_counts[2], worlds), "float32"),
        Prior0: T.Tensor((element_counts[0], worlds, 4), "float32"),
        Prior1: T.Tensor((element_counts[1], worlds, 2), "float32"),
        Prior2: T.Tensor((element_counts[2], worlds, 4), "float32"),
        Prior2Tail: T.Tensor((element_counts[2], worlds, 2), "float32"),
        ResidentRecords: T.Tensor((1, 1, steps, soft_storage, 9), id_dtype),
        PrepareRecords: T.Tensor((1, 1, 1, prepare_storage, 9), id_dtype),
        ResidentSteps: T.Tensor((soft_storage,), "int32"),
        PlaneState: T.Tensor((plane_storage, n, 4, worlds), "float32"),
        PlaneActive: T.Tensor((plane_storage, n, worlds), "int32"),
        PlaneDepth: T.Tensor((plane_storage, n, worlds), "float32"),
        PlaneTable: T.Tensor((worlds, plane_storage, 22), "float32"),
        BodyPose: T.Tensor(
            (worlds if bodies else 1, body_storage, 7 if bodies else 1), "float32"
        ),
        BodyParams: T.Tensor((worlds if bodies else 1, body_storage, 10), "float32"),
        BodyMassMatrix: T.Tensor(
            (body_storage, 10, worlds if bodies else 1), "float32"
        ),
        BodyTargetInertia: T.Tensor(
            (worlds if bodies else 1, body_storage, 12), "float32"
        ),
        BodyMode: T.Tensor((body_storage,), "int32"),
        BodyRanges: T.Tensor((body_ranges,), "int32"),
        BodyInverse: T.Tensor(
            (
                body_storage,
                6 if bodies else 1,
                6 if bodies else 1,
                worlds if bodies else 1,
            ),
            "float32",
        ),
        JointIds: T.Tensor((joint_storage, 3), "int32"),
        JointJacobian: T.Tensor(
            (worlds if bodies else 1, joint_storage, 13, 12), "float32"
        ),
        JointWeight: T.Tensor((worlds if bodies else 1, joint_storage, 13), "float32"),
        JointOffsets: T.Tensor((body_ranges,), "int32"),
        JointEntries: T.Tensor((joint_entries,), "int32"),
        PcgInv: T.Tensor((size, 6, worlds), "float32"),
        PcgResidual: T.Tensor((size, 3, worlds), "float32"),
        PcgDirection: T.Tensor((size, 3, worlds), "float32"),
        PcgAction: T.Tensor((size, 3, worlds), "float32"),
        PcgDisplacement: T.Tensor((size, 3, worlds), "float32"),
        PcgScalars: T.Tensor((3, worlds), "float32"),
        PcgDiagnostic: T.Tensor((worlds, 3), "int32"),
        RFHistory: T.Tensor((size, 3, worlds), "float32"),
        RFImage: T.Tensor((size, 3, worlds), "float32"),
        RFScalars: T.Tensor((5, worlds), "float32"),
        GeometryScale: T.Tensor((5,), "float32"),
        MaterialScale: T.Tensor((3, 6), "float32"),
        planes: T.int32,
        prepare_count: T.int32,
        inner: T.int32,
        joints: T.int32,
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        with T.Kernel(worlds, threads=threads) as w:
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            xyz = T.alloc_shared((n, 4), "float32")
            vectors = T.alloc_shared((6, size, 3), "float32")
            inv = T.alloc_shared((size, 6), "float32")
            bi = T.alloc_shared((body_storage, 6, 6), "float32")
            scalars = T.alloc_shared((3,), "float32")
            rf = T.alloc_shared((5,), "float32")
            stats = T.alloc_shared((3,), "float32")
            tangent0 = T.alloc_shared((element_counts[0], 33), "float32")
            tangent1 = T.alloc_shared((element_counts[1], 13), "float32")
            tangent2 = T.alloc_shared((element_counts[2], 33), "float32")
            output0 = T.alloc_shared((element_counts[0], 3, 3), "float32")
            output1 = T.alloc_shared((element_counts[1], 1), "float32")
            output2 = T.alloc_shared((element_counts[2], 4, 3), "float32")
            plane_tangent = T.alloc_shared((n, 6), "float32")
            action_cache = (tangent0, tangent1, tangent2)
            soft_parts = T.alloc_shared((soft_tile, material_parts, 3), "float32")
            body_partial = T.alloc_shared((body_tile, body_parts // 32, 6), "float32")
            # Zero world stride: each block owns one world; numerical macros
            # retain the same global-world indexing for their immutable inputs.
            Q = T.make_tensor_from_addr(
                xyz.access_ptr("r"),
                (n, 3),
                "float32",
                strides=(4, 1),
                storage_scope="shared",
            )
            Positions = T.make_tensor_from_addr(
                xyz.access_ptr("r"),
                (n, worlds, 4),
                "float32",
                strides=(4, 0, 1),
                storage_scope="shared",
            )
            X = T.make_tensor_from_addr(
                vectors.access_ptr("rw", offset=0),
                (size, 3, worlds),
                "float32",
                strides=(3, 1, 0),
                storage_scope="shared",
            )
            R = T.make_tensor_from_addr(
                vectors.access_ptr("rw", offset=3 * size),
                (size, 3, worlds),
                "float32",
                strides=(3, 1, 0),
                storage_scope="shared",
            )
            P = T.make_tensor_from_addr(
                vectors.access_ptr("rw", offset=6 * size),
                (size, 3, worlds),
                "float32",
                strides=(3, 1, 0),
                storage_scope="shared",
            )
            E = T.make_tensor_from_addr(
                vectors.access_ptr("rw", offset=9 * size),
                (size, 3, worlds),
                "float32",
                strides=(3, 1, 0),
                storage_scope="shared",
            )
            A = T.make_tensor_from_addr(
                vectors.access_ptr("rw", offset=12 * size),
                (size, 3, worlds),
                "float32",
                strides=(3, 1, 0),
                storage_scope="shared",
            )
            Image = T.make_tensor_from_addr(
                vectors.access_ptr("rw", offset=15 * size),
                (size, 3, worlds),
                "float32",
                strides=(3, 1, 0),
                storage_scope="shared",
            )
            Inv = T.make_tensor_from_addr(
                inv.access_ptr("r"),
                (size, 6, worlds),
                "float32",
                strides=(6, 1, 0),
                storage_scope="shared",
            )
            BodyInv = T.make_tensor_from_addr(
                bi.access_ptr("r"),
                (body_storage, 6, 6, worlds),
                "float32",
                strides=(36, 6, 1, 0),
                storage_scope="shared",
            )
            Scalars = T.make_tensor_from_addr(
                scalars.access_ptr("rw"),
                (3, worlds),
                "float32",
                strides=(1, 0),
                storage_scope="shared",
            )
            RF = T.make_tensor_from_addr(
                rf.access_ptr("rw"),
                (5, worlds),
                "float32",
                strides=(1, 0),
                storage_scope="shared",
            )
            for v, k in T.Parallel(n, 4):
                xyz[v, k] = Q32[v, w, k]
            for v, k in T.Parallel(size, 3):
                X[v, k, w] = 0
                R[v, k, w] = PcgResidual[v, k, w]
                P[v, k, w] = PcgDirection[v, k, w]
                E[v, k, w] = PcgDirection[v, k, w]
            for v, k in T.Parallel(size, 6):
                inv[v, k] = PcgInv[v, k, w]
            if bodies:
                for body, j, k in T.Parallel(body_count, 6, 6):
                    bi[body, j, k] = BodyInverse[body, j, k, w]
            for k in T.Parallel(5):
                rf[k] = 0
            for k in T.Parallel(3):
                scalars[k] = 0
            T.sync_threads()
            state = WorldState(I, F, Q, layout)
            contacts = LocalContacts(ContactData, ContactResponse, None, SlotWeights)
            plane = PlaneContacts(
                PlaneState, PlaneActive, PlaneDepth, PlaneTable, planes
            )
            catalog = MaterialCatalog(
                (Geo0, Geo1, Geo2),
                (Geo0Tail, Geo1, Geo2Tail),
                (Mat0, Mat1, Mat2),
                (Mat0Tail, Mat1Tail, Mat2Tail),
            )
            history = MaterialHistory(Prior0, Prior1, Prior2, Prior2Tail)
            if planes > 0:
                for vertex in T.Parallel(n):
                    cf = T.alloc_local((3,), "float32")
                    ch = T.alloc_local((3, 3), "float32")
                    for i in T.unroll(3):
                        cf[i] = 0
                        for j in T.unroll(3):
                            ch[i, j] = 0
                    plane_force(vertex, w, plane, F, Q, layout, LocalSystem(cf, ch))
                    for i in T.unroll(3):
                        for j in T.unroll(i, 3):
                            plane_tangent[vertex, sym_index(i, j, 3)] = ch[i, j]
                T.sync_threads()
            if prepare_count:
                for element_id in T.Parallel(prepare_count):
                    kind = T.int32(PrepareRecords[0, 0, 0, element_id, 0])
                    e = T.int32(PrepareRecords[0, 0, 0, element_id, 1])
                    corner = T.int32(PrepareRecords[0, 0, 0, element_id, 2])
                    g = T.int32(PrepareRecords[0, 0, 0, element_id, 3])
                    m = T.int32(PrepareRecords[0, 0, 0, element_id, 4])
                    vertex = T.int32(PrepareRecords[0, 0, 0, element_id, 5 + corner])
                    x = T.alloc_local((4, 3), "float32")
                    corners = T.alloc_local((4, 1), "int32")
                    qcenter = T.alloc_local((4,), "float32")
                    ff = T.alloc_local((3,), "float32")
                    hh = T.alloc_local((3, 3), "float32")
                    gtmp = T.alloc_local((1, 8), "float32")
                    gttmp = T.alloc_local((1,), "float32")
                    mtmp = T.alloc_local((1, 4), "float32")
                    mttmp = T.alloc_local((1, 2), "float32")
                    for k in T.unroll(4):
                        qcenter[k] = xyz[vertex, k]
                    tables = MaterialTables(
                        gtmp, gttmp, mtmp, mttmp, GeometryScale, MaterialScale
                    )
                    access = GenericAccess(
                        PrepareRecords, Positions, qcenter, 0, 0, 0, element_id, w
                    )
                    consume_record(
                        kind,
                        ElementState(e, corner, x, corners),
                        access,
                        state,
                        LocalSystem(ff, hh),
                        tables,
                        catalog,
                        history,
                        g,
                        m,
                        w,
                        "prepare_action",
                        P,
                        material_kinds,
                        action_cache=action_cache,
                    )
                T.sync_threads()
            for iteration in T.serial(inner):
                if prepare_count:
                    for element_id in T.Parallel(prepare_count):
                        kind = T.int32(PrepareRecords[0, 0, 0, element_id, 0])
                        e = T.int32(PrepareRecords[0, 0, 0, element_id, 1])
                        corner = T.int32(PrepareRecords[0, 0, 0, element_id, 2])
                        g = T.int32(PrepareRecords[0, 0, 0, element_id, 3])
                        m = T.int32(PrepareRecords[0, 0, 0, element_id, 4])
                        vertex = T.int32(
                            PrepareRecords[0, 0, 0, element_id, 5 + corner]
                        )
                        x = T.alloc_local((4, 3), "float32")
                        corners = T.alloc_local((4, 1), "int32")
                        qcenter = T.alloc_local((4,), "float32")
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        gtmp = T.alloc_local((1, 8), "float32")
                        gttmp = T.alloc_local((1,), "float32")
                        mtmp = T.alloc_local((1, 4), "float32")
                        mttmp = T.alloc_local((1, 2), "float32")
                        for k in T.unroll(4):
                            qcenter[k] = xyz[vertex, k]
                        tables = MaterialTables(
                            gtmp, gttmp, mtmp, mttmp, GeometryScale, MaterialScale
                        )
                        access = GenericAccess(
                            PrepareRecords, Positions, qcenter, 0, 0, 0, element_id, w
                        )
                        if kind == 0 and material_kinds & 1 != 0:
                            for i in T.unroll(3):
                                output0[e, 0, i] = 0
                            for c in T.unroll(1, 3):
                                for i in T.unroll(3):
                                    ff[i] = 0
                                vertex = T.int32(
                                    PrepareRecords[0, 0, 0, element_id, 5 + c]
                                )
                                for i in T.unroll(4):
                                    qcenter[i] = xyz[vertex, i]
                                consume_record(
                                    0,
                                    ElementState(e, c, x, corners),
                                    access,
                                    state,
                                    LocalSystem(ff, hh),
                                    tables,
                                    catalog,
                                    history,
                                    g,
                                    m,
                                    w,
                                    "action",
                                    P,
                                    1,
                                    action_cache=action_cache,
                                )
                                for i in T.unroll(3):
                                    output0[e, c, i] = ff[i]
                                    output0[e, 0, i] -= ff[i]
                        if kind == 2 and material_kinds & 4 != 0:
                            for i in T.unroll(3):
                                output2[e, 0, i] = 0
                            for c in T.unroll(1, 4):
                                for i in T.unroll(3):
                                    ff[i] = 0
                                vertex = T.int32(
                                    PrepareRecords[0, 0, 0, element_id, 5 + c]
                                )
                                for i in T.unroll(4):
                                    qcenter[i] = xyz[vertex, i]
                                consume_record(
                                    2,
                                    ElementState(e, c, x, corners),
                                    access,
                                    state,
                                    LocalSystem(ff, hh),
                                    tables,
                                    catalog,
                                    history,
                                    g,
                                    m,
                                    w,
                                    "action",
                                    P,
                                    4,
                                    action_cache=action_cache,
                                )
                                for i in T.unroll(3):
                                    output2[e, c, i] = ff[i]
                                    output2[e, 0, i] -= ff[i]
                        if kind == 1 and material_kinds & 2 != 0:
                            value = T.alloc_var("float32", init=0)
                            for c in T.unroll(4):
                                vertex = T.int32(
                                    PrepareRecords[0, 0, 0, element_id, 5 + c]
                                )
                                for i in T.unroll(3):
                                    value += tangent1[e, 3 * c + i] * P[vertex, i, w]
                            output1[e, 0] = value
                    T.sync_threads()
                if soft_n:
                    for v, part in T.Parallel(soft_tile, material_parts):
                        ff = T.alloc_local((3,), "float32")
                        hh = T.alloc_local((3, 3), "float32")
                        for k in T.unroll(3):
                            ff[k] = 0
                        if v < soft_n:
                            if (
                                I[layout[Field.particle_flags] + v] & 1 != 0
                                and F[layout[Field.particle_mass] + v] > 0
                            ):
                                for batch in T.serial(T.ceildiv(steps, material_parts)):
                                    step = material_parts * batch + part
                                    if step < ResidentSteps[v]:
                                        kind = T.int32(
                                            ResidentRecords[0, 0, step, v, 0]
                                        )
                                        e = T.int32(ResidentRecords[0, 0, step, v, 1])
                                        corner = T.int32(
                                            ResidentRecords[0, 0, step, v, 2]
                                        )
                                        for i in T.unroll(3):
                                            if kind == 0:
                                                ff[i] += output0[e, corner, i]
                                            elif kind == 1:
                                                ff[i] += (
                                                    tangent1[e, 12]
                                                    * tangent1[e, 3 * corner + i]
                                                    * output1[e, 0]
                                                )
                                            elif kind == 2:
                                                ff[i] += output2[e, corner, i]
                                contact_action(
                                    state,
                                    contacts,
                                    SlotIds,
                                    P,
                                    ff,
                                    v,
                                    part,
                                    w,
                                    BodyPose,
                                    soft_n,
                                    bodies,
                                    parts=material_parts,
                                )
                        for k in T.unroll(3):
                            soft_parts[v, part, k] = ff[k]
                    T.sync_threads()
                    for v in T.Parallel(soft_tile):
                        if v < soft_n:
                            free = (
                                I[layout[Field.particle_flags] + v] & 1 != 0
                                and F[layout[Field.particle_mass] + v] > 0
                            )
                            for j in T.unroll(3):
                                value = T.alloc_var("float32", init=0)
                                if free:
                                    value = (
                                        F[layout[Field.particle_mass] + v]
                                        * (
                                            1.0
                                            / (
                                                F[layout[Field.dt]]
                                                * F[layout[Field.dt]]
                                            )
                                        )
                                        * P[v, j, w]
                                    )
                                    if planes > 0:
                                        for k in T.unroll(3):
                                            value += (
                                                plane_tangent[v, sym_index(j, k, 3)]
                                                * P[v, k, w]
                                            )
                                    for part in T.unroll(material_parts):
                                        value += soft_parts[v, part, j]
                                A[v, j, w] = value
                if bodies:
                    for body, lane in T.Parallel(body_tile, body_parts):
                        accum = T.alloc_local((6,), "float32")
                        for a in T.unroll(6):
                            accum[a] = 0
                        if body < body_count:
                            start, end = (
                                soft_n + BodyRanges[body],
                                soft_n + BodyRanges[body + 1],
                            )
                            lo, hi = (
                                I[layout[Field.contact_offsets] + start],
                                I[layout[Field.contact_offsets] + end],
                            )
                            for idx in T.serial(T.ceildiv(hi - lo, body_parts)):
                                pos = lo + body_parts * idx + lane
                                if pos < hi:
                                    body_contact(
                                        I,
                                        Q,
                                        BodyPose,
                                        SlotIds,
                                        SlotWeights,
                                        ContactData,
                                        ContactResponse,
                                        P,
                                        layout,
                                        body,
                                        w,
                                        pos,
                                        soft_n,
                                        bodies,
                                        "action",
                                        False,
                                        accum,
                                    )
                            if planes > 0:
                                for idx in T.serial(T.ceildiv(end - start, body_parts)):
                                    vertex = start + body_parts * idx + lane
                                    if vertex < end:
                                        body_plane(
                                            F,
                                            Q,
                                            I,
                                            BodyPose,
                                            P,
                                            PlaneState,
                                            PlaneActive,
                                            PlaneDepth,
                                            PlaneTable,
                                            layout,
                                            planes,
                                            vertex,
                                            body,
                                            w,
                                            soft_n,
                                            bodies,
                                            "action",
                                            accum,
                                            tangent=plane_tangent,
                                        )
                            if joints > 0:
                                count = JointOffsets[body + 1] - JointOffsets[body]
                                for idx in T.serial(T.ceildiv(13 * count, body_parts)):
                                    row = idx * body_parts + lane
                                    if row < 13 * count:
                                        entry = JointEntries[
                                            JointOffsets[body] + row // 13
                                        ]
                                        joint, side, r = entry // 2, entry % 2, row % 13
                                        force = T.alloc_local((1,), "float32")
                                        joint_action_row(
                                            JointIds,
                                            JointJacobian,
                                            JointWeight,
                                            P,
                                            soft_n,
                                            joint,
                                            w,
                                            r,
                                            force,
                                        )
                                        for a in T.unroll(6):
                                            accum[a] += (
                                                JointJacobian[w, joint, r, 6 * side + a]
                                                * force[0]
                                            )
                        for shift in T.unroll(5):
                            for a in T.unroll(6):
                                accum[a] += T.call_extern(
                                    "float32",
                                    "__shfl_down_sync",
                                    T.uint32(4294967295),
                                    accum[a],
                                    16 >> shift,
                                    32,
                                )
                        if lane % 32 == 0:
                            for a in T.unroll(6):
                                body_partial[body, lane // 32, a] = accum[a]
                    T.sync_threads()
                    for body in T.Parallel(body_tile):
                        if body < body_count:
                            accum = T.alloc_local((6,), "float32")
                            for a in T.unroll(6):
                                accum[a] = 0
                                for part in T.unroll(body_parts // 32):
                                    accum[a] += body_partial[body, part, a]
                            h = T.alloc_local((6, 6), "float32")
                            f = T.alloc_local((6,), "float32")
                            body_inertia(
                                BodyPose,
                                BodyParams,
                                BodyMassMatrix,
                                BodyTargetInertia,
                                AllF,
                                P,
                                layout,
                                soft_n,
                                body,
                                w,
                                "action",
                                h,
                                f,
                            )
                            for a in T.unroll(6):
                                A[soft_n + 2 * body + a // 3, a % 3, w] = (
                                    T.if_then_else(
                                        BodyMode[body] == 0, f[a] + accum[a], 0.0
                                    )
                                )
                T.sync_threads()
                values0 = T.alloc_fragment((unit_tile,), "float32")
                sums0 = T.alloc_fragment((1,), "float32")
                values1 = T.alloc_fragment((unit_tile,), "float32")
                sums1 = T.alloc_fragment((1,), "float32")
                values2 = T.alloc_fragment((unit_tile,), "float32")
                sums2 = T.alloc_fragment((1,), "float32")
                for unit in T.Parallel(unit_tile):
                    s0 = T.alloc_var("float32", init=0)
                    s1 = T.alloc_var("float32", init=0)
                    s2 = T.alloc_var("float32", init=0)
                    if unit < units:
                        v = T.if_then_else(
                            unit < soft_n, unit, soft_n + 2 * (unit - soft_n)
                        )
                        dims = T.if_then_else(unit < soft_n, 3, 6) if bodies else 3
                        for k in T.unroll(6 if bodies else 3):
                            if k < dims:
                                pk, ak = (
                                    P[v + k // 3, k % 3, w],
                                    A[v + k // 3, k % 3, w],
                                )
                                if iteration == 0:
                                    s0 += pk * pk
                                    s1 += pk * ak
                                    s2 += pk * R[v + k // 3, k % 3, w]
                                    Image[v + k // 3, k % 3, w] = ak
                                else:
                                    s0 += pk * ak
                    values0[unit], values1[unit], values2[unit] = s0, s1, s2
                T.reduce_sum(values0, sums0, dim=0)
                if T.get_thread_binding() == 0:
                    stats[0] = sums0[0]
                T.reduce_sum(values1, sums1, dim=0)
                if T.get_thread_binding() == 0:
                    stats[1] = sums1[0]
                T.reduce_sum(values2, sums2, dim=0)
                if T.get_thread_binding() == 0:
                    stats[2] = sums2[0]
                T.sync_threads()
                if T.get_thread_binding() == 0:
                    if iteration == 0:
                        rf_seed_scalars(stats, RF, PcgDiagnostic, w)
                    else:
                        Scalars[2, w] = stats[0]
                T.sync_threads()
                for unit in T.Parallel(unit_tile):
                    s0 = T.alloc_var("float32", init=0)
                    s1 = T.alloc_var("float32", init=0)
                    s2 = T.alloc_var("float32", init=0)
                    if unit < units:
                        v = T.if_then_else(
                            unit < soft_n, unit, soft_n + 2 * (unit - soft_n)
                        )
                        dims = T.if_then_else(unit < soft_n, 3, 6) if bodies else 3
                        old = T.alloc_local((6 if bodies else 3,), "float32")
                        r = T.alloc_local((6 if bodies else 3,), "float32")
                        z = T.alloc_local((6 if bodies else 3,), "float32")
                        for k in T.unroll(6 if bodies else 3):
                            if k < dims:
                                old[k] = R[v + k // 3, k % 3, w]
                        if iteration == 0 and bodies != 0:
                            block_precondition(
                                Inv, BodyInv, v, w, soft_n, bodies, old, z
                            )
                            for k in T.unroll(6):
                                if k < dims:
                                    s2 += old[k] * z[k]
                        alpha = T.alloc_var("float32", init=RF[1, w])
                        if iteration > 0:
                            parity = (iteration - 1) % 2
                            alpha = 0
                            if (
                                Scalars[parity, w] > 0
                                and Scalars[2, w] > 0
                                and Scalars[2, w] < T.infinity("float32")
                            ):
                                alpha = Scalars[parity, w] / Scalars[2, w]
                            elif unit == 0 and Scalars[parity, w] > 0:
                                T.atomic_add(PcgDiagnostic[w, 1], 1)
                        for k in T.unroll(6 if bodies else 3):
                            if k < dims:
                                r[k] = old[k] - alpha * A[v + k // 3, k % 3, w]
                                R[v + k // 3, k % 3, w] = r[k]
                                X[v + k // 3, k % 3, w] += (
                                    alpha * P[v + k // 3, k % 3, w]
                                )
                        block_precondition(Inv, BodyInv, v, w, soft_n, bodies, r, z)
                        for k in T.unroll(6 if bodies else 3):
                            if k < dims:
                                A[v + k // 3, k % 3, w] = z[k]
                                s0 += r[k] * z[k]
                                s1 += Image[v + k // 3, k % 3, w] * z[k]
                                if iteration > 0:
                                    s2 += (
                                        Image[v + k // 3, k % 3, w]
                                        * P[v + k // 3, k % 3, w]
                                    )
                    values0[unit], values1[unit], values2[unit] = s0, s1, s2
                T.reduce_sum(values0, sums0, dim=0)
                if T.get_thread_binding() == 0:
                    stats[0] = sums0[0]
                T.reduce_sum(values1, sums1, dim=0)
                if T.get_thread_binding() == 0:
                    stats[1] = sums1[0]
                T.reduce_sum(values2, sums2, dim=0)
                if T.get_thread_binding() == 0:
                    stats[2] = sums2[0]
                T.sync_threads()
                if T.get_thread_binding() == 0:
                    if iteration == 0:
                        rf_seed_update_scalars(
                            stats, Scalars, RF, PcgDiagnostic, w, bodies
                        )
                    else:
                        rf_update_scalars(
                            stats,
                            Scalars,
                            RF,
                            PcgDiagnostic,
                            (iteration - 1) % 2,
                            w,
                            bodies,
                        )
                T.sync_threads()
                for v, k in T.Parallel(size, 3):
                    rho = T.if_then_else(
                        iteration == 0, Scalars[0, w], Scalars[iteration % 2, w]
                    )
                    beta = T.alloc_var("float32", init=0)
                    valid = T.alloc_var("bool", init=RF[4, w] != 0)
                    if iteration > 0:
                        valid = valid and Scalars[2, w] > 0
                        if Scalars[(iteration - 1) % 2, w] > 0 and Scalars[2, w] > 0:
                            beta = rho / Scalars[(iteration - 1) % 2, w]
                    tentative = T.if_then_else(
                        valid, A[v, k, w] + beta * P[v, k, w], 0.0
                    )
                    P[v, k, w] = T.if_then_else(
                        RF[4, w] != 0 and (not bodies or rho > 0),
                        tentative - RF[2, w] * E[v, k, w],
                        0.0,
                    )
                T.sync_threads()
            for v, k in T.Parallel(size, 3):
                rho = Scalars[(inner - 1) % 2, w]
                scale = T.if_then_else(rho > 0, T.rsqrt(rho), 1.0)
                RFHistory[v, k, w] = P[v, k, w] * scale
                RFImage[v, k, w] = Image[v, k, w]
                PcgDisplacement[v, k, w] = X[v, k, w]
                PcgResidual[v, k, w] = R[v, k, w]
                PcgDirection[v, k, w] = P[v, k, w]
                PcgAction[v, k, w] = A[v, k, w]
                if v < soft_n:
                    AllD[w, 3 * v + k] = X[v, k, w]
            for k in T.Parallel(3):
                PcgScalars[k, w] = Scalars[k, w]
            for k in T.Parallel(5):
                RFScalars[k, w] = RF[k, w]

    return main
