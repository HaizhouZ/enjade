"""Canonical self-contact state and compact consumer bindings."""

import ast
import torch
from .tile_contact_slots import make_slot_stage


def slot_source(source, worlds, cap, layout, name):
    tree = ast.parse(source)
    factory = next(x for x in tree.body if isinstance(x, ast.FunctionDef))
    main = next(x for x in factory.body if isinstance(x, ast.FunctionDef))
    for arg in main.args.args:
        if arg.arg in ("ContactData", "ContactResponse"):
            width = 16 if arg.arg == "ContactData" else 5
            arg.annotation.args[0] = ast.parse(
                repr((worlds, width, cap)), mode="eval"
            ).body
    extra = {}
    if name == "contact_response":
        extra.update(
            SlotRows=(worlds, cap), SlotIds=(worlds, 4, cap), SlotState=(worlds, 4, cap)
        )
    if name in ("contact_response", "uniform", "generic"):
        extra["SlotWeights"] = (worlds, 4, cap)
    for key, shape in extra.items():
        dtype = "int32" if key in ("SlotRows", "SlotIds") else "float32"
        main.args.args.append(
            ast.arg(
                arg=key,
                annotation=ast.parse(
                    f'T.Tensor({shape!r},"{dtype}")', mode="eval"
                ).body,
            )
        )
    if name in ("uniform", "generic"):
        tree.body.insert(
            0,
            ast.parse("from vertex_lab.tile_contact_slots import slot_contact").body[0],
        )

    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if ast.unparse(node.func) == "cached_contact":
                node.func = ast.Name(id="slot_contact", ctx=ast.Load())
                node.args.append(ast.Name(id="SlotWeights", ctx=ast.Load()))
            return node

        def visit_Assign(self, node):
            if (
                name == "contact_response"
                and ast.unparse(node.targets[0]) == "e"
                and ast.unparse(node.value) == "idx"
            ):
                node.value = ast.parse("SlotRows[w,idx]", mode="eval").body
            return self.generic_visit(node)

        def visit_Subscript(self, node):
            self.generic_visit(node)
            if name != "contact_response" or not isinstance(node.value, ast.Name):
                return node
            owner = node.value.id
            if owner not in (
                "ContactData",
                "ContactResponse",
                "AllLam",
                "AllKs",
                "AllI",
                "AllF",
            ):
                return node
            idx = node.slice.elts
            if owner in ("ContactData", "ContactResponse"):
                node.slice.elts = [idx[3], idx[2], idx[1]]
            elif owner == "AllLam":
                node = ast.parse(
                    f"SlotState[w,({ast.unparse(idx[1])})%3,e]", mode="eval"
                ).body
            elif owner == "AllKs":
                node = ast.parse("SlotState[w,3,e]", mode="eval").body
            elif owner in ("AllI", "AllF"):
                s = ast.unparse(idx[1])
                for field, target, width in (
                    ("contact_ids", "SlotIds", 4),
                    ("contact_weights", "SlotWeights", 4),
                    ("contact_slip_offset", None, 3),
                ):
                    prefix = f"layout[Field.{field}] + {width} * e"
                    if s.startswith(prefix):
                        node = (
                            ast.Constant(0.0)
                            if target is None
                            else ast.parse(
                                f"{target}[w,({s[len(prefix) :].lstrip(' +') or '0'}),e]",
                                mode="eval",
                            ).body
                        )
            return node

    return ast.unparse(ast.fix_missing_locations(Rewrite().visit(tree))) + "\n"


class ContactSlots:
    def __init__(self, batch):
        self.batch = batch
        for world in batch.worlds:
            world.direct_contacts = True
        w = batch.worlds[0]
        self.layout = tuple(map(int, w.header))
        self.cap = w.cap
        size = 1 << (2 * w.cap - 1).bit_length()
        shapes = dict(
            keys=(3, w.cap),
            ids=(4, w.cap),
            weights=(4, w.cap),
            data=(16, w.cap),
            state=(4, w.cap),
            seen=(w.cap,),
            free=(w.cap,),
            free_count=(),
            previous=(w.cap,),
            control=(4,),
            rows=(w.cap,),
            births=(w.cap,),
            table=(size,),
            mask=((w.nc + 31) // 32, w.cap),
        )
        self.tensors = {}
        for name, shape in shapes.items():
            key = "contact_slot_" + name
            dtype = (
                torch.float32
                if name in ("weights", "data", "state")
                else torch.uint32
                if name == "mask"
                else torch.int32
            )
            values = []
            for world in batch.worlds:
                if not hasattr(world, key):
                    value = torch.zeros(shape, dtype=dtype, device="cuda")
                    if name == "free":
                        value.copy_(
                            torch.arange(
                                w.cap - 1, -1, -1, device="cuda", dtype=torch.int32
                            )
                        )
                    elif name in ("table", "free_count"):
                        value.fill_(w.cap)
                    elif name in ("ids", "rows"):
                        value.fill_(-1)
                    setattr(world, key, value)
                values.append(getattr(world, key))
            axis = -1 if name == "mask" else 0
            combined = torch.stack(values, dim=axis)
            batch.storage[key] = combined
            self.tensors[name] = combined
            for wi, world in enumerate(batch.worlds):
                setattr(
                    world,
                    key,
                    combined.select(combined.ndim - 1 if axis == -1 else 0, wi),
                )
        self.response = torch.zeros((batch.size, 5, w.cap), device="cuda")
        batch.storage["contact_slot_response"] = self.response
        self.kernels = {
            mode: make_slot_stage(
                batch.size, w.n, w.ni, w.nf, w.cap, w.nc, self.layout, mode
            )
            for mode in (
                "clear",
                "match",
                "retire",
                "birth",
                "hash_clear",
                "scatter",
                "finish",
            )
        }

    def bind(self, local):
        local.values.update(
            ContactData=self.tensors["data"],
            ContactResponse=self.response,
            ColorMask=self.tensors["mask"],
            SlotRows=self.tensors["rows"],
            SlotIds=self.tensors["ids"],
            SlotWeights=self.tensors["weights"],
            SlotState=self.tensors["state"],
        )

    def attach(self, local):
        b = self.batch
        w = b.worlds[0]
        self.args = [
            b.args[0].view(b.size, w.ni),
            b.args[1].view(b.size, w.nf),
            b.args[2].view(b.size, w.n, 3),
            b.args[3].view(b.size, w.n, 3),
            b.args[4].view(b.size, w.n),
            b.storage["count"],
            b.storage["keys"],
            b.storage["settings"],
        ]
        self.args += [
            self.tensors[name]
            for name in (
                "keys",
                "ids",
                "weights",
                "data",
                "state",
                "seen",
                "free",
                "free_count",
                "previous",
                "control",
                "rows",
                "births",
                "table",
                "mask",
            )
        ]
        self.args += [
            b.storage["degrees"],
            b.storage["cursor"],
            local.values["ContactH"],
            local.values["ContactPrevious"],
        ]
        self.geometry = None
        if b.search_cache is not None:
            if b.search_cache.grouped is not None:
                self.geometry = b.search_cache.grouped
                self.geometry.extra = [
                    self.tensors[key]
                    for key in (
                        "keys",
                        "ids",
                        "weights",
                        "data",
                        "state",
                        "seen",
                        "control",
                        "rows",
                        "births",
                        "table",
                        "mask",
                    )
                ] + [b.storage["degrees"]]
                return

    def begin(self, first, prediction):
        if self.geometry is not None:
            self.geometry.first = first
            self.geometry.prediction = prediction
            if not prediction and not getattr(
                self.batch.search_cache, "prepared", False
            ):
                self.run("clear")

    def run(self, mode, first=False, reference=False):
        self.kernels[mode](*self.args, int(first), int(reference))

    def finish(self, reference=False):
        self.run("finish", reference=reference)

    def adapt(self, source, name):
        return slot_source(source, self.batch.size, self.cap, self.layout, name)
