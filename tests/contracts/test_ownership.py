"""Follow live EnJade dependencies, including captured callbacks, outside timed execution."""

from collections import deque
from functools import partial
from types import FunctionType, MemberDescriptorType, MethodType
from weakref import ReferenceType

import numpy as np
import pytest
from cuda.bindings import driver
from solver_helpers import box, seed_section

from enjade import CudaRod, Simulation, SimulationCfg

from .scenes import make, mixed, pinned_strand, solids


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


def graph_storage(sim):
    # Allocation IDs detect address recycling without keeping the buffers alive.
    data = sim._solvers[0].assembly.data
    bindings = []
    for tensor in (sim._status, data.rows, data.forces, getattr(data, "active", None)):
        if tensor is None or not tensor.numel():
            continue
        pointer = tensor.data_ptr()
        code, base, length = driver.cuMemGetAddressRange(pointer)
        assert code == driver.CUresult.CUDA_SUCCESS
        size = tensor.numel() * tensor.element_size()
        assert int(base) <= pointer <= int(base) + length - size
        code, key = driver.cuPointerGetAttribute(driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_BUFFER_ID, pointer)
        assert code == driver.CUresult.CUDA_SUCCESS
        bindings.append((pointer, size, int(key)))
    return bindings


def replay(owner):
    sim = owner if isinstance(owner, Simulation) else owner.simulation
    storage = graph_storage(sim)
    owner.step()
    assert graph_storage(sim) == storage
    check(sim)


@pytest.mark.parametrize("scene", [mixed, solids])
def test_ownership(scene):
    model = scene()
    if model.obstacles:
        model.obstacles = (box(mode="static"),)
    cfg = SimulationCfg(dt=.002 if model.fluids else .001)
    model = model.to_model(cfg)
    sim, peer = Simulation(model, cfg=cfg), Simulation(model, cfg=cfg)
    if model.bonded:
        assert sim.world.bonds.bound is sim.world and peer.world.bonds.bound is peer.world
        assert model.bonded.bound is None
        sim.world.set_forces([0, 0, .001], material="rod")
    assert sim.mpm.x.data_ptr() != peer.mpm.x.data_ptr()
    initial = {name: peer.positions(name) for name in model.assets}
    sim.enable_graph()
    replay(sim)
    assert seed_section(sim.topology, 0, gap=.004)
    check(sim)
    for name, before in initial.items():
        np.testing.assert_array_equal(peer.positions(name), before)


@pytest.mark.parametrize("fraction", [0., .5])
def test_standalone_controller_stays_outside_world(fraction):
    strand = pinned_strand()
    rod = CudaRod(strand, .002, contact=True)
    load = np.zeros_like(strand.x)
    load[10, 0] = .01
    rod.set_load(forces=load, torques=load * .01, gravity=0)
    mass = rod.mass.sum()
    replay(rod)
    assert seed_section(rod, 10, fraction, gap=.0018)
    assert rod.rods[0].pinned[0] and not rod.rods[1].pinned[0]
    np.testing.assert_allclose(rod.forces.sum(0), load.sum(0))
    np.testing.assert_allclose(rod.torques.sum(0), load.sum(0) * .01)
    assert rod.mass.sum() == pytest.approx(mass)
    replay(rod)
    rod.download()
    assert np.isfinite(rod.fit_error)


def test_mesh_ownership():
    sim = make(n=1)
    sim.step()
    check(sim)
