"""Body-owned coupled action: CSR, planes and joints reduce before publication."""

# ruff: noqa: E741
import tilelang.language.common as T
from .fields import Field
from .tile_body_local import body_contact, body_plane, body_inertia, body_publish
from .tile_joint import joint_action_row


from vertex_lab.kernel_api import (
    make_body_action as make_body_action,
)


def body_action_program(cached=False, rf=False, witnesses=False):
    if witnesses:
        raise ValueError("Only the native triangle contact ABI is supported")
    (
        worlds,
        n,
        ni,
        nf,
        cap,
        bodies,
        size,
        plane_storage,
        products,
        joint_rows,
        joint_entries,
    ) = (
        T.dynamic(x)
        for x in (
            "worlds",
            "n",
            "ni",
            "nf",
            "cap",
            "bodies",
            "size",
            "plane_storage",
            "products",
            "joint_rows",
            "joint_entries",
        )
    )

    plane_vertices = T.dynamic("plane_vertices")

    @T.prim_func
    def main(
        AllI: T.Tensor((worlds, ni), "int32"),
        AllF: T.Tensor((worlds, nf), "float32"),
        AllQ: T.Tensor((worlds, 3 * n), "float32"),
        BodyPose: T.Tensor((worlds, bodies, 7), "float32"),
        BodyParams: T.Tensor((worlds, bodies, 10), "float32"),
        BodyMassMatrix: T.Tensor((bodies, 10, worlds), "float32"),
        BodyMode: T.Tensor((bodies,), "int32"),
        BodyRanges: T.Tensor((bodies + 1,), "int32"),
        BodyTargetInertia: T.Tensor((worlds, bodies, 12), "float32"),
        BodyInverse: T.Tensor((bodies, 6, 6, worlds), "float32"),
        SlotIds: T.Tensor((worlds, 4, cap), "int32"),
        SlotWeights: T.Tensor((worlds, 4, cap), "float32"),
        ContactData: T.Tensor((worlds, 16, cap), "float32"),
        ContactResponse: T.Tensor((worlds, 5, cap), "float32"),
        PlaneState: T.Tensor((plane_storage, n, 4, worlds), "float32"),
        PlaneActive: T.Tensor((plane_storage, n, worlds), "int32"),
        PlaneDepth: T.Tensor((plane_storage, n, worlds), "float32"),
        PlaneTable: T.Tensor((worlds, plane_storage, 22), "float32"),
        JointIds: T.Tensor((joint_rows, 3), "int32"),
        JointJacobian: T.Tensor((worlds, joint_rows, 13, 12), "float32"),
        JointWeight: T.Tensor((worlds, joint_rows, 13), "float32"),
        JointOffsets: T.Tensor((bodies + 1,), "int32"),
        JointEntries: T.Tensor((joint_entries,), "int32"),
        PcgResidual: T.Tensor((size, 3, worlds), "float32"),
        PcgDirection: T.Tensor((size, 3, worlds), "float32"),
        PcgAction: T.Tensor((size, 3, worlds), "float32"),
        PcgDisplacement: T.Tensor((size, 3, worlds), "float32"),
        PcgProducts: T.Tensor((1, products, worlds), "float32"),
        PcgDiagnostic: T.Tensor((worlds, 3), "int32"),
        RFHistory: T.Tensor(
            (size if rf else 1, 3 if rf else 1, worlds if rf else 1), "float32"
        ),
        RFImage: T.Tensor(
            (size if rf else 1, 3 if rf else 1, worlds if rf else 1), "float32"
        ),
        RFSeed: T.Tensor(
            (3 if rf else 1, products if rf else 1, worlds if rf else 1), "float32"
        ),
        BodyPlaneTangent: T.Tensor((worlds, plane_vertices, 6), "float32"),
        planes: T.int32,
        offset: T.int32,
    ):
        layout = T.make_tensor(AllI.access_ptr("rw"), (ni,), "int32")
        soft_n = size - 2 * bodies
        with T.Kernel(bodies, worlds, threads=128) as (body, w):
            I = T.make_tensor(AllI.access_ptr("rw", offset=w * ni), (ni,), "int32")
            F = T.make_tensor(AllF.access_ptr("rw", offset=w * nf), (nf,), "float32")
            Q = T.make_tensor(
                AllQ.access_ptr("rw", offset=w * 3 * n), (n, 3), "float32"
            )
            tangent_cache = T.make_tensor(
                BodyPlaneTangent.access_ptr("rw", offset=w * plane_vertices * 6),
                (plane_vertices, 6),
                "float32",
            )
            values = T.alloc_fragment((128, 6), "float32")
            sums = T.alloc_fragment((6,), "float32")
            total = T.alloc_shared((6,), "float32")
            # Proxy chunks are contiguous, one chunk per point. Their ranges
            # therefore also delimit one contiguous contact-incidence interval.
            start = soft_n + BodyRanges[body]
            end = soft_n + BodyRanges[body + 1]
            for lane in T.Parallel(128):
                accum = T.alloc_local((6,), "float32")
                for a in T.unroll(6):
                    accum[a] = 0
                lo = I[layout[Field.contact_offsets] + start]
                hi = I[layout[Field.contact_offsets] + end]
                for idx in T.serial(T.ceildiv(hi - lo, 128)):
                    pos = lo + idx * 128 + lane
                    if pos < hi:
                        body_contact(
                            I,
                            Q,
                            BodyPose,
                            SlotIds,
                            SlotWeights,
                            ContactData,
                            ContactResponse,
                            PcgDirection,
                            layout,
                            body,
                            w,
                            pos,
                            soft_n,
                            bodies,
                            "action",
                            cached,
                            accum,
                            witnesses,
                        )
                if planes > 0:
                    for idx in T.serial(T.ceildiv(end - start, 128)):
                        vertex = start + idx * 128 + lane
                        if vertex < end:
                            body_plane(
                                F,
                                Q,
                                I,
                                BodyPose,
                                PcgDirection,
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
                                tangent=tangent_cache,
                                tangent_offset=soft_n,
                            )
                count = JointOffsets[body + 1] - JointOffsets[body]
                for idx in T.serial(T.ceildiv(13 * count, 128)):
                    row = idx * 128 + lane
                    if row < 13 * count:
                        entry = JointEntries[JointOffsets[body] + row // 13]
                        joint, side, r = entry // 2, entry % 2, row % 13
                        force = T.alloc_local((1,), "float32")
                        joint_action_row(
                            JointIds,
                            JointJacobian,
                            JointWeight,
                            PcgDirection,
                            soft_n,
                            joint,
                            w,
                            r,
                            force,
                        )
                        for a in T.unroll(6):
                            accum[a] += (
                                JointJacobian[w, joint, r, 6 * side + a] * force[0]
                            )
                for a in T.unroll(6):
                    values[lane, a] = accum[a]
            T.reduce_sum(values, sums, dim=0)
            for a in T.Parallel(6):
                total[a] = sums[a]
            T.sync_threads()
            if T.get_thread_binding() == 0:
                h = T.alloc_local((6, 6), "float32")
                f = T.alloc_local((6,), "float32")
                body_inertia(
                    BodyPose,
                    BodyParams,
                    BodyMassMatrix,
                    BodyTargetInertia,
                    AllF,
                    PcgDirection,
                    layout,
                    soft_n,
                    body,
                    w,
                    "action",
                    h,
                    f,
                )
                for a in T.unroll(6):
                    f[a] += total[a]
                body_publish(
                    BodyMode,
                    BodyInverse,
                    PcgDiagnostic,
                    PcgResidual,
                    PcgDisplacement,
                    PcgDirection,
                    PcgAction,
                    PcgProducts,
                    RFHistory,
                    RFImage,
                    RFSeed,
                    soft_n,
                    body,
                    w,
                    offset,
                    "action",
                    rf,
                    h,
                    f,
                )

    return main
