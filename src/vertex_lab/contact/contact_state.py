# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E741
"""Contact slot/history ownership, physical response and ordered incidence publication."""

from functools import partial

from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.fields import Field
from vertex_lab.common.launch import arguments_for, bind
from vertex_lab.model.preparation import arange


class ContactSlots:
    def __init__(self, batch):
        self.batch = batch
        for world in batch.worlds:
            world.direct_contacts = True
        w = batch.worlds[0]
        self.layout = tuple(map(int, w.header))
        self.cap = w.cap
        shapes = dict(
            keys=(2, w.cap),
            ids=(4, w.cap),
            weights=(4, w.cap),
            data=(32 if w.model.analytic_collision else 16, w.cap),
            state=(w.cap, 8),
            seen=(w.cap,),
            free=(w.cap,),
            free_count=(),
            previous=(w.cap,),
            control=(4,),
            rows=(w.cap,),
            births=(w.cap,),
            order_rank=(4 * w.cap,),
            order_work=(8 * w.cap,),
            order_offsets=(2, w.n + 1),
            response_heads=(4 * w.cap + 2,),
            response_geometry=(w.cap, 24 if w.model.analytic_collision else 12),
        )
        self.tensors = {}
        for name, shape in shapes.items():
            key = "contact_slot_" + name
            dtype = (
                gpu.float32
                if name in ("weights", "data", "state", "response_geometry")
                else gpu.int32
            )
            values = []
            for world in batch.worlds:
                if not hasattr(world, key):
                    value = gpu.zeros(shape, dtype=dtype, device="cuda")
                    if name == "response_heads":
                        value[: 3 * w.cap].fill_(-1)
                        value[3 * w.cap : 4 * w.cap].copy_(arange(w.cap))
                    elif name == "response_geometry":
                        value.view(gpu.int32)[:, 8:10].fill_(-1)
                    elif name == "free":
                        value.copy_(arange(w.cap, reverse=True))
                    elif name == "free_count":
                        value.fill_(w.cap)
                    elif name in ("ids", "rows"):
                        value.fill_(-1)
                    elif name == "order_rank":
                        value.fill_(-1)
                    setattr(world, key, value)
                values.append(getattr(world, key))
            combined = gpu.stack(values, dim=0)
            batch.storage[key] = combined
            self.tensors[name] = combined
            for wi, world in enumerate(batch.worlds):
                setattr(
                    world,
                    key,
                    combined[wi],
                )
        self.response = gpu.zeros((batch.size, 5, w.cap), device="cuda")
        batch.storage["contact_slot_response"] = self.response
        self.inputs = gpu.empty((batch.size, w.cap, 20), device="cuda")
        batch.storage["contact_slot_inputs"] = self.inputs
        self.kernels = {
            mode: bind(
                load_kernel(
                    "contact.contact_slots.slot_stage_program",
                    mode,
                    128,
                    bool(self.layout[Field.shape_geometry]),
                ),
                scalars=(
                    max(
                        max(1, (w.n + 128 - 1) // 128),
                        min((w.cap + 128 - 1) // 128, max(1, 128 // batch.size)),
                    ),
                ),
            )
            for mode in ("finish",)
        }

    def bind(self, local):
        local.values.update(
            ContactData=self.tensors["data"],
            ContactResponse=self.response,
            ContactInputs=self.inputs,
            SlotRows=self.tensors["rows"],
            SlotIds=self.tensors["ids"],
            SlotWeights=self.tensors["weights"],
            SlotState=self.tensors["state"],
            ContactCounts=self.batch.storage["count"],
        )

    def attach(self, local):
        b, w = self.batch, self.batch.worlds[0]
        self.local = local
        W = b.size
        self.values = {
            "".join(word.title() for word in name.split("_")): value
            for name, value in self.tensors.items()
        }
        self.values.update(
            I=b.args[0].view(W, w.ni),
            F=b.args[1].view(W, w.nf),
            Q=b.args[2].view(W, w.n, 3),
            Counts=b.storage["count"],
            Settings=b.storage["settings"],
            Degrees=b.storage["degrees"],
            Cursor=b.storage["cursor"],
        )
        self.calls = {}

    def prepare(self, mode, kernel, **values):
        inputs = (
            self.values
            | dict(
                BodyPose=self.local.values["BodyPose"],
                BodyPrior=self.local.values["BodyPrior"],
            )
            | values
        )
        self.calls[mode] = tuple(
            partial(kernel, *arguments_for(kernel, inputs | dict(first=first)))
            for first in (0, 1)
        )

    def run(self, mode, first=False):
        self.calls[mode][int(first)]()

    def finish(self, *, positions=None):
        if positions is None:
            self.run("finish")
        else:
            # Only the AL position input differs; no device packing or new stage.
            call = self.calls["finish"][0]
            args = list(call.args)
            args[call.func.argument_names.index("Q")] = positions
            call.func(*args)


def build_contact_areas(model):
    if len(model.data["tet_indices"]):
        raise ValueError(
            "Area-weighted contact currently supports shells and rigid bodies"
        )
    if model.contact.reference_area <= 0:
        raise ValueError("A positive fixed contact reference area is required")
    from vertex_lab.model.preparation import contact_areas

    return contact_areas(model)


class ContactArea:
    def __init__(self, dual):
        from vertex_lab.common import runtime as gpu

        from vertex_lab.common.fields import Field

        b = dual.batch
        w = b.worlds[0]
        s = b.contact_slots
        self.enabled = bool(s.layout[Field.contact_area_enabled])
        if not self.enabled:
            return
        self.weight = gpu.ones((b.size, w.cap), device="cuda")
        b.storage["contact_slot_area_weight"] = self.weight
        for i, world in enumerate(b.worlds):
            world.contact_slot_area_weight = self.weight[i]
        self.kernel = bind(
            load_kernel("contact.contact_area.contact_area_program"),
            scalars=(max(1, min((w.cap + 127) // 128, (w.n + 127) // 128)),),
        )
        self.args = (
            b.args[0].view(b.size, w.ni),
            b.args[1].view(b.size, w.nf),
            dual.anchor,
            s.tensors["ids"],
            s.tensors["weights"],
            s.tensors["state"],
            s.tensors["rows"],
            b.storage["count"],
            b.contact_slots.response,
            self.weight,
            s.inputs,
            b.compact_local.values["ContactSources"],
            b.compact_local.values["ContactEnds"],
        )

    def apply(self):
        if self.enabled:
            from vertex_lab.common import runtime as gpu

            with gpu.trace("stage/contact_refresh/area_partition"):
                self.kernel(*self.args)


class ResponseDedup:
    def __init__(self, batch):
        self.batch = batch
        self.geometry = batch.contact_slots.tensors["response_geometry"]
        self.heads = batch.contact_slots.tensors["response_heads"]

    def bind_trial(self, trial, trial_pose):
        b, slots = self.batch, self.batch.contact_slots
        w, W = b.worlds[0], b.size
        analytic = w.model.analytic_collision
        slots.values.update(
            BodyPose=slots.local.values["BodyPose"],
            BodyPrior=slots.local.values["BodyPrior"],
        )
        for mode in ("clear", "finish"):
            slots.prepare(mode, slots.kernels[mode])
        slots.calls["retire"] = (slots.kernels["retire"],) * 2
        values = slots.values | {
            "Slot" + name: value for name, value in slots.values.items()
        }
        values.update(
            Keys=b.storage["keys"],
            Count=b.storage["count"],
            Geometry=self.geometry,
            Heads=self.heads,
            Queue=b.search_cache.grouped.queue,
            Sizes=b.search_cache.grouped.sizes,
            DatGeometry=self.geometry,
            BodyPose=b.body_pose,
            Trial=trial,
            Response=slots.response,
            Inputs=slots.inputs,
            TrialPose=trial_pose,
        )
        retain = bind(
            load_kernel(
                "contact.contact_geometry.persistent_geometry_program", analytic
            ),
            scalars=(max(1, min((w.cap + 127) // 128, 128 // W)),),
        )
        slots.prepare("retain", retain, **values)
        produce = bind(
            load_kernel(
                "contact.contact_identity.response_geometry_program",
                analytic,
            ),
            scalars=(max(1, 128 // W),),
        )
        self.produce = partial(produce, *arguments_for(produce, values))
        publish = bind(
            load_kernel(
                "contact.contact_identity.response_publish_fused_program", analytic
            ),
            scalars=(min((w.cap + 127) // 128, max(1, 128 // W)),),
        )
        self.publish = tuple(
            partial(
                publish,
                *arguments_for(
                    publish,
                    values
                    | dict(first=first, BodyPose=slots.local.values["BodyPrior"]),
                ),
            )
            for first in (0, 1)
        )
        birth = bind(
            load_kernel("contact.contact_slots.response_birth_program", analytic),
            scalars=(
                max((w.n + 127) // 128, min((w.cap + 127) // 128, max(1, 128 // W))),
            ),
        )
        slots.prepare(
            "birth", birth, Trial=trial, Response=slots.response, Inputs=slots.inputs
        )

    def refresh(self, first):
        with gpu.trace("stage/contact_refresh/persistent_geometry"):
            self.batch.contact_slots.run("retain", first)
        with gpu.trace("stage/contact_refresh/geometry"):
            self.produce()
        with gpu.trace("stage/contact_refresh/response_publish"):
            self.publish[int(first)]()
