"""Two-worker compact local stage for the evolving Simulation pipeline."""

import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .compact_static_plan import build_compact_static_plan, merge_static_groups
from .compact_static_codegen import arguments, local_source, stage_source
from .compact_uniform_codegen import uniform_source
from .compact_cooperative_codegen import cooperative_source
from .compact_runtime_codegen import (
    contact_source,
    local_residency,
    world_major,
)
from .fields import Field
from .vertex_ordering import reorder_model


def compile_source(source):
    digest = hashlib.sha256(source.encode()).hexdigest()
    root = Path.home() / ".cache" / "vertex_lab" / "compact2"
    root.mkdir(parents=True, exist_ok=True)
    path = root / (digest + ".py")
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        temporary.write_text(source)
        temporary.replace(path)
    name = "vertex_compact_" + digest
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    module = sys.modules[name]
    tree = ast.parse(source)
    factory = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "factory"
    )
    main = next(n for n in factory.body if isinstance(n, ast.FunctionDef))
    return module.factory(), tuple(a.arg for a in main.args.args), digest


class CompactLocal:
    def __init__(self, group, args, status, *, plane_store=None, contact_slots=None):
        started = time.perf_counter()
        self.worlds = len(group)
        w = group[0]
        self.n, self.ni, self.nf, self.cap = w.n, w.ni, w.nf, w.cap
        self.layout = tuple(map(int, w.header))
        payloads = []
        for world in group:
            model, _, _ = reorder_model(world.model, world.vertex_order)
            payloads.append(dict(model.data, reference=model.rest))
        self.plan = build_compact_static_plan(payloads)
        self.material_revisions = tuple(x.material_revision for x in group)
        self.values = dict(
            zip(
                ("AllI", "AllF", "AllQ", "AllD", "Factors", "AllLam", "AllKs"),
                (x.view(self.worlds, -1) for x in args),
            )
        )
        self.values["Status"] = status
        self.contact_slots = contact_slots
        if contact_slots is not None:
            contact_slots.bind(self)
        if plane_store is not None:
            plane_store.bind(self)
        self.kernels, self.bindings, self.hashes = {}, {}, {}
        reps = {f"GRep{k}": x for k, x in enumerate(self.plan["greps"])}
        reps.update({f"MRep{k}": x for k, x in enumerate(self.plan["mreps"])})
        reps["BendGeoIds"] = self.plan["gi"][1].astype(
            self.plan["metadata"]["id_dtype"]
        )
        for arg in arguments(self.plan, self.ni, self.nf, self.cap):
            declaration = ast.parse("def f(" + arg + "): pass").body[0].args.args[0]
            name = declaration.arg
            if name in self.values:
                continue
            shape = ast.literal_eval(declaration.annotation.args[0])
            dtype = getattr(torch, ast.literal_eval(declaration.annotation.args[1]))
            value = torch.zeros(shape, dtype=dtype, device="cuda")
            if name in reps and reps[name].size:
                value.copy_(torch.as_tensor(reps[name], device="cuda"))
            self.values[name] = value
        if "ColorMask" not in self.values:
            self.values["ColorMask"] = torch.zeros(
                ((w.nc + 31) // 32, self.cap, self.worlds),
                dtype=torch.uint32,
                device="cuda",
            )
        for stage in ("tables", "prior"):
            source = stage_source(
                self.plan, self.ni, self.nf, self.cap, self.layout, stage
            )
            self._add(stage, world_major(source, self.worlds))
        from .tile_compact_apply import make_compact_apply

        apply_kernel = make_compact_apply(
            self.worlds, self.n, self.ni, self.nf, self.layout
        )
        self.kernels["apply"] = (
            apply_kernel,
            (
                "AllI",
                "AllF",
                "AllQ",
                "AllD",
                "Factors",
                "Q16",
                "Error",
                "Status",
                "color",
            ),
        )
        self.hashes["apply"] = hashlib.sha256(
            apply_kernel.get_kernel_source().encode()
        ).hexdigest()
        # Physical prediction has no color subset; retain its full-state apply.
        self.kernels["prediction_apply"] = self.kernels["apply"]
        self.hashes["prediction_apply"] = self.hashes["apply"]
        from .tile_indexed_apply import make_indexed_apply

        max_color = max(
            int(np.bincount(world.model.data["particle_colors"]).max())
            for world in group
        )
        apply_kernel = make_indexed_apply(
            self.worlds,
            self.n,
            self.ni,
            self.nf,
            self.layout,
            max_color,
            contiguous=w.vertex_order == "color_spatial",
        )
        self.kernels["apply"] = (apply_kernel, self.kernels["apply"][1])
        self.hashes["apply"] = hashlib.sha256(
            apply_kernel.get_kernel_source().encode()
        ).hexdigest()
        for stage in ("prepare", "response"):
            if stage == "prepare" and contact_slots is not None:
                continue
            self._add(
                "contact_" + stage,
                contact_source(
                    self.worlds,
                    self.n,
                    self.ni,
                    self.nf,
                    self.cap,
                    w.nc,
                    self.layout,
                    stage,
                    live=plane_store is not None or contact_slots is not None,
                ),
            )
        uniform = merge_static_groups(self.plan)
        generic = next((g for g in self.plan["groups"] if g.program is None), None)
        self.local_names = []
        for name, grouping in (("uniform", uniform), ("generic", generic)):
            if grouping is None:
                continue
            is_uniform = name == "uniform"
            source = (uniform_source if is_uniform else local_source)(
                self.plan, grouping, self.ni, self.nf, self.cap, self.layout
            )
            counts = []
            if is_uniform:
                counts = [
                    max(
                        int(row[4 : 7 if row[0] == 0 else 8].max())
                        for row in grouping.arrays["Ops"][p, : int(s)]
                    )
                    + 1
                    for p, s in enumerate(grouping.arrays["Steps"])
                ]
            source = cooperative_source(
                source,
                uniform=is_uniform,
                worlds=self.worlds,
                steps=grouping.counts[0],
                contact_offset=self.layout[Field.contact_offsets],
                counts=counts,
                aliases=grouping.counts[1],
            )
            source = local_residency(source)
            if plane_store is not None:
                from .plane_store import plane_local_source

                source = plane_local_source(
                    source, self.worlds, self.n, plane_store.planes, self.layout
                )
            self._add(name, world_major(source, self.worlds))
            self.bindings[name] = {
                k: torch.as_tensor(v, device="cuda") for k, v in grouping.arrays.items()
            }
            if is_uniform:
                self.bindings[name]["AliasCounts"] = torch.as_tensor(
                    counts, dtype=torch.int32, device="cuda"
                )
            self.local_names.append(name)
        # Independent branches retain the color-entry snapshot and join before DAT.
        self.local_names.sort(key=lambda name: name != "generic")
        self.fork = torch.cuda.Event()
        self.streams = {name: torch.cuda.Stream() for name in self.local_names}
        self.done = {name: torch.cuda.Event() for name in self.local_names}
        self.setup_seconds = time.perf_counter() - started

    def _add(self, name, source):
        if self.contact_slots is not None:
            source = self.contact_slots.adapt(source, name)
        kernel, names, digest = compile_source(source)
        self.kernels[name] = (kernel, names)
        self.hashes[name] = digest

    def _run(self, name, color=0):
        kernel, names = self.kernels[name]
        values = self.values | self.bindings.get(name, {})
        kernel(*(color if key == "color" else values[key] for key in names))

    def prepare(self, *args):
        self.values["Error"].zero_()
        self._run("tables")
        self._run("prior")

    def refresh(self, *args):
        if self.contact_slots is None:
            self._run("contact_prepare")

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        self._run("contact_response", color)
        main = torch.cuda.current_stream()
        self.fork.record(main)
        for name in self.local_names:
            stream = self.streams[name]
            stream.wait_event(self.fork)
            with torch.cuda.stream(stream):
                self._run(name, color)
                self.done[name].record(stream)
        for event in self.done.values():
            main.wait_event(event)

    def apply(self, *args):
        self._run("apply", args[-1])

    def prediction_apply(self, *args):
        self._run("prediction_apply", -1)

    @property
    def bytes(self):
        return sum(
            x.numel() * x.element_size()
            for k, x in self.values.items()
            if k
            not in (
                "AllI",
                "AllF",
                "AllQ",
                "AllD",
                "Factors",
                "AllLam",
                "AllKs",
                "Status",
            )
        ) + sum(
            x.numel() * x.element_size()
            for b in self.bindings.values()
            for x in b.values()
        )
