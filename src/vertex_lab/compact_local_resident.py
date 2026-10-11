"""Static topology binding and resource eligibility for a resident local solve."""

import numpy as np
import torch
from vertex_lab.kernel_api import make_resident_local


def power2(n):
    return 1 << (max(1, n) - 1).bit_length()


class ResidentLocal:
    def __init__(self, rf):
        base = rf.base
        model = base.pcg_group[0].model
        soft, bodies, n = model.soft_vertex_count, base.bodies, base.geometry_n
        spec = base.plan["spec"]
        threads = power2(max(32, 4 * power2(soft), 64 * power2(bodies)))
        # Primary state plus reduction scratch; the compiler's actual usage is
        # checked by compilation and retained in the measurement artifacts.
        shared = 4 * (
            (10 if len(model.planes) else 4) * n
            + 24 * base.n
            + 36 * max(1, bodies)
            + 12 * power2(soft)
            + 12 * power2(bodies)
            + 4 * threads
            + 11
            + 42 * max(1, spec.nt)
            + 14 * max(1, spec.ne)
            + 45 * max(1, spec.nz)
        )
        device = torch.cuda.get_device_properties(base.direction.device)
        self.resources = dict(threads=threads, shared_bytes=shared)
        self.eligible = (
            threads <= device.max_threads_per_block
            and shared <= device.shared_memory_per_block_optin
        )
        if not self.eligible:
            return
        plan = base.plan
        steps = max([1] + [g.steps for g in plan["groups"]])
        records = np.full(
            (1, 1, steps, max(1, soft), 9),
            plan["metadata"]["sentinel"],
            dtype=plan["metadata"]["id_dtype"],
        )
        counts = np.zeros(max(1, soft), dtype=np.int32)
        seen = np.zeros(soft, dtype=bool)
        kinds = 0
        for group in plan["groups"]:
            kinds |= group.material_kinds
            for block, row in enumerate(group.arrays["Jobs"][0]):
                for lane, vertex in enumerate(row):
                    if 0 <= vertex < soft:
                        assert not seen[vertex]
                        seen[vertex] = True
                        source = group.arrays["Generic"][0, block, :, lane]
                        records[0, 0, : len(source), vertex] = source
                        valid = np.flatnonzero(
                            source[:, 0] != plan["metadata"]["sentinel"]
                        )
                        counts[vertex] = int(valid[-1] + 1) if len(valid) else 0
        assert seen.all()
        elements = {}
        for group in plan["groups"]:
            for row in group.arrays["Generic"].reshape(-1, 9):
                if row[0] != plan["metadata"]["sentinel"]:
                    elements.setdefault((int(row[0]), int(row[1])), row)
        preparation = np.full(
            (1, 1, 1, max(1, len(elements)), 9),
            plan["metadata"]["sentinel"],
            dtype=records.dtype,
        )
        for i, key in enumerate(sorted(elements)):
            preparation[0, 0, 0, i] = elements[key]
        bind = dict(
            PrepareRecords=torch.as_tensor(preparation, device="cuda"),
            ResidentRecords=torch.as_tensor(records, device="cuda"),
            ResidentSteps=torch.as_tensor(counts, device="cuda"),
            PcgScalars=base.scalars,
            BodyInverse=base.body_inverse,
        )
        if not bodies:
            for name, shape, dtype in (
                ("BodyParams", (1, 1, 10), torch.float32),
                ("BodyMassMatrix", (1, 10, 1), torch.float32),
                ("BodyTargetInertia", (1, 1, 12), torch.float32),
                ("BodyMode", (1,), torch.int32),
                ("BodyRanges", (1,), torch.int32),
                ("JointIds", (1, 3), torch.int32),
                ("JointJacobian", (1, 1, 13, 12), torch.float32),
                ("JointWeight", (1, 1, 13), torch.float32),
                ("JointOffsets", (1,), torch.int32),
                ("JointEntries", (1,), torch.int32),
            ):
                bind[name] = torch.zeros(shape, device="cuda", dtype=dtype)
        spec = plan["spec"]
        kernel = make_resident_local(
            n=n,
            soft_n=soft,
            bodies=bodies,
            worlds=base.worlds,
            ni=base.ni,
            nf=base.nf,
            cap=base.cap,
            layout=base.layout,
            geo_counts=tuple(map(len, plan["greps"])),
            mat_counts=tuple(map(len, plan["mreps"])),
            element_counts=(spec.nt, spec.ne, spec.nz),
            geometry_scales=spec.scales,
            material_scales=plan["mat_scales"],
            id_dtype=plan["metadata"]["id_dtype"],
            sentinel=plan["metadata"]["sentinel"],
            steps=steps,
            material_kinds=kinds,
            prepare_count=len(elements),
            planes=len(model.planes),
            joints=len(model.joints),
            joint_entries=len(base.values["JointEntries"]) if bodies else 1,
            inner=base.inner,
            threads=threads,
        )
        self.local = base.local
        self.local.bindings["resident_local"] = bind
        self.local._register("resident_local", kernel)

    def __call__(self):
        if not self.eligible:
            raise RuntimeError("The complete local working set does not fit one block")
        with torch.cuda.nvtx.range("stage/local_pcg/resident"):
            self.local._run("resident_local")
