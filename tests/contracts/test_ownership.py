"""Follow live EnJade dependencies, including captured callbacks, outside timed execution."""

from collections import deque
from functools import partial
from types import FunctionType, MemberDescriptorType, MethodType
from weakref import ReferenceType

import pytest
from solver_helpers import box

from enjade import CudaRod, Simulation, SimulationCfg

from .scenes import make, mixed, solids, strand


def references(obj):
    if isinstance(obj, ReferenceType):
        yield "()", obj()
    elif isinstance(obj, MethodType):
        yield "__self__", obj.__self__
    elif isinstance(obj, FunctionType):
        for name, cell in zip(
            obj.__code__.co_freevars, obj.__closure__ or (), strict=True
        ):
            try:
                yield name, cell.cell_contents
            except ValueError:  # Unbound cell
                continue
        yield "defaults", obj.__defaults__
        yield "kwargs", obj.__kwdefaults__
    elif isinstance(obj, partial):
        yield "func", obj.func
        yield "args", obj.args
        yield "kwargs", obj.keywords
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield "key", k
            yield k if isinstance(k, str) else "value", v
    elif isinstance(obj, (tuple, list, set, frozenset)):
        yield from enumerate(obj)
    elif obj.__class__.__module__.startswith("enjade."):
        yield from getattr(obj, "__dict__", {}).items()
        for cls in obj.__class__.__mro__:
            for name, field in vars(cls).items():
                if isinstance(field, MemberDescriptorType) and hasattr(obj, name):
                    yield name, getattr(obj, name)


def forbidden(roots, types):
    pending = deque(roots.items())
    seen = set()
    while pending:
        path, obj = pending.popleft()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, types):
            yield f"{path} -> {obj.__class__.__name__}"
            continue
        pending.extend((f"{path}.{name}", value) for name, value in references(obj))


def check(sim):
    w = sim.world
    (s,) = sim._solvers
    controllers = (Simulation, type(s), type(sim._execution))
    problems = list(
        forbidden(
            dict(
                rod=w.rod,
                flow=w.flow,
                particles=w.mpm,
                bonds=w.bonds,
                world=w,
                assembly=s.assembly,
                grid=s._mpm,
                dat=s.dat,
            ),
            controllers + (type(s.pcg),),
        )
    )
    problems.extend(forbidden(dict(pcg=s.pcg), controllers + (type(w),)))
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("scene", [mixed, solids])
def test_ownership(scene):
    model = scene()
    if model.obstacles:
        model.obstacles = (box(mode="static"),)
    sim = Simulation(model, cfg=SimulationCfg(dt=0.002 if model.fluids else 0.001))
    sim.enable_graph()
    sim.step()
    check(sim)
    assert sim.topology.cut(
        sim.positions("rope" if model.fluids else "rod")[0, :2].mean(0),
        (1, 0, 0),
        material="rod",
        gap=0.004,
    )
    check(sim)


def test_standalone_controller_stays_outside_world():
    rod = CudaRod(strand(), 0.002, contact=True)
    rod.step()
    check(rod.simulation)
    rod.cut(5, gap=0.004)
    rod.step()
    check(rod.simulation)


def test_mesh_ownership():
    sim = make(n=1)
    sim.step()
    check(sim)
