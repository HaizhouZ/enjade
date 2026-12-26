"""Flat AOT entry points for the nested Hybrid DAT workspaces."""
import inspect
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass as c
from cutlass import cute
from cutlass.cute.runtime import make_fake_stream

from enjade.aot.declarations import variants
from enjade.contact import dat_joint as joint, dat_rows as rows, dat_simplex as lp
from . import analytic

# Lowercase letters denote contiguous buffers, uppercase letters by-value scalars.
_TYPES = dict(i=c.Int32, f=c.Float32, d=c.Float64, u=c.Uint32, b=c.Uint8,
              l=c.Uint64, I=c.Int32, L=c.Int64, D=c.Float64, F=c.Float32,
              B=c.Boolean, H=c.Uint64)
_SOURCE = joint.SpatialSourceRows(*"iiiiiidddddfffffffiiIIIIIDFFBi")
_WORK = lp.Work(*"iiidd")
_COMMON = (_WORK, "i", "f", lp.Compact("i", "i"), "u", "d")
_PRICING = lp.PricingWorkspace(*"ddiii")


class Launch(NamedTuple):
    function: object
    arguments: tuple
    threads: int = 0
    cooperative: bool = False


def inventory():
    yield Launch(joint.decompose_velocity, tuple("ffIdi"), 128)
    yield Launch(joint.prepare_point_modes, (_SOURCE, *"fiIIdfdd"), 128)
    yield Launch(joint.joint_rows, tuple("ffdididd"), 128)
    yield Launch(joint.spatial_select_prepared, (_SOURCE, *"diIuiii"))
    yield Launch(joint.spatial_pack_cached_velocity, (_SOURCE, *"iiddd"))
    yield Launch(joint.prepare_objective, tuple("ffdifdIIdifiiddIiI"))
    yield Launch(joint.tighten_final, tuple("iiddff"), 128)
    yield Launch(joint.restore_ratios, tuple("fdiI"), 128)
    yield Launch(joint.accept_spatial_motion, tuple("fdffdfIIifffi"), 128)
    yield Launch(joint.pack_rigid_rows, tuple("ffiiddI"), 128)
    yield Launch(joint.pack_ordered_rows, tuple("ffiiddIi"), 128)
    yield Launch(analytic.pack_spatial, tuple("ffddiiddiddIIIdiIi"), 128)
    yield Launch(analytic.fold_modes, tuple("iddifII"), 128)
    yield Launch(analytic.check_modes, tuple("iddiffIIiD"), 128)
    yield Launch(rows.state_gate, tuple("iIH"), 1)
    yield Launch(rows.predict_face, (*"iddiffffffuddfffI", 16, "I"))
    for op in range(3):
        yield Launch(rows.live_gate, (*"iIiiiiiIi", op, "H"))
    for width in rows.COMPONENT_WIDTHS:
        yield Launch(rows.live_select, (*"iddffdi iibuddfflliii iidd uiiIIID".replace(" ", ""), width, "I"))
    for corner in (False, True):
        yield Launch(rows.dat_screen_and_certify_batch, (*"iiddfffiilffiIID", corner, "I"))
    for path in ("full", "subset", "direct"):
        subset = path == "subset"
        q = lp.Input(*"iddfiId", "u" if subset else None)
        cache = lp.COLD_BASIS if path == "full" else None
        if subset:
            cache = lp.BasisCache(*"iiiiidddiiiidi")
        common = (q, *_COMMON)
        if path == "full":
            yield Launch(rows.initialize_batch, tuple("iiI"), 128)
            yield Launch(lp.price_rigid, (q, _WORK, lp.Compact("i", "i"), *"fiud"))
            yield Launch(rows.dat_dispatch_entry, (q, *"ffii", 256, *"IDH"))
            yield Launch(rows.dat_prepare_batch, (*common, "L", cache, _PRICING, "I", "i", "I"))
        if path == "direct":
            yield Launch(lp.direct_prepare, (q, _WORK, *"ifui"), lp.Width, True)
            yield Launch(lp.direct_finish, (q, _WORK, *"ifufiiDiiH"), lp.Width, True)
        else:
            yield Launch(lp.subset_front, (*common, *"fiiD", "i" if subset else None, cache, _PRICING, "H"), lp.Width, True)
            yield Launch(lp.full_prepare, (*common, "L", cache, _PRICING), lp.Width, True)
        yield Launch(lp.dat_solve_prepared, (*common, "L", cache, _PRICING, *"fiiD"))
        yield Launch(lp.price_grid, (q, _WORK, lp.Compact("i", "i"), *"fiud", cache, "I"))
        if path != "direct":
            yield Launch(lp.certify_and_publish, (q, _WORK, *"ffiiDI"))


def flatten(args):
    for arg in args:
        if isinstance(arg, tuple):
            yield from flatten(arg)
        else:
            yield arg


def key(fn, args):
    parts = [fn.__name__]
    for i, value in enumerate(flatten(args)):
        if value is None or type(value) in (int, bool):
            parts.append(f"p{i}_{int(value) if value is not None else 'none'}")
    return "_".join(parts)


def unpack(schema, values):
    def read(field):
        if isinstance(field, tuple):
            return type(field)(*(read(member) for member in field))
        return next(values) if isinstance(field, str) else field
    return tuple(map(read, schema))


def emit(spec, values):
    operands = unpack(spec.arguments, iter(values))
    if spec.threads:
        spec.function(*operands).launch(grid=[values[-2], 1, 1], block=[spec.threads, 1, 1],
                                       cooperative=spec.cooperative, stream=values[-1])
    else:
        spec.function(*operands, values[-1])


def launcher(spec):
    @cute.jit
    def entry(*args):
        emit(spec, args)

    entry.__name__ = key(spec.function, spec.arguments)
    kinds = [x for x in flatten(spec.arguments) if isinstance(x, str)]
    if spec.threads:
        kinds.append("I")
    entry.kinds = kinds
    types = [cute.Tensor if x.islower() else _TYPES[x] for x in kinds]
    param = inspect.Parameter
    inspect.unwrap(entry).__signature__ = inspect.Signature([
        param(f"arg{i}", param.POSITIONAL_OR_KEYWORD, annotation=t) for i, t in enumerate(types)
    ] + [param("stream", param.POSITIONAL_OR_KEYWORD, annotation=cuda.CUstream)])
    return variants(())(entry)


SPECS = {key(s.function, s.arguments): s for s in inventory()}
for _spec in SPECS.values():
    _entry = launcher(_spec)
    globals()[_entry.__name__] = _entry
del _entry


def aot_exports():
    for spec in inventory():
        name = key(spec.function, spec.arguments)
        yield globals()[name], (), "hybrid_" + name


def aot_arguments(function, choices):
    def make(kind):
        dtype = _TYPES[kind]
        if kind.islower():
            return cute.runtime.make_fake_tensor(dtype, (cute.sym_int32(),), (1,))
        return dtype(0)
    return (*map(make, function.kinds), make_fake_stream())
