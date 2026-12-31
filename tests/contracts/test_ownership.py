"""Follow live EnJade dependencies, including captured callbacks, outside timed execution."""

from collections import deque
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from types import FunctionType, MemberDescriptorType, MethodType
from typing import TypeGuard
from weakref import ReferenceType

import numpy as np
import pytest
from cuda.bindings import driver
from solver_helpers import box

from enjade import SceneCfg, Simulation, SimulationCfg
from enjade.api.rod import CudaRod

from .scenes import make, mixed, pinned_strand, solids


def object_dict(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def object_collection(
    value: object,
) -> TypeGuard[tuple[object, ...] | list[object] | set[object] | frozenset[object]]:
    return isinstance(value, (tuple, list, set, frozenset))


def references(obj: object) -> Iterator[tuple[str | int, object]]:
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
    elif object_dict(obj):
        for k, v in obj.items():
            yield "key", k
            yield k if isinstance(k, str) else "value", v
    elif object_collection(obj):
        yield from enumerate(obj)
    elif obj.__class__.__module__.startswith("enjade."):
        attributes: dict[str, object] = getattr(obj, "__dict__", {})
        yield from attributes.items()
        for cls in obj.__class__.__mro__:
            for name, field in vars(cls).items():
                if isinstance(field, MemberDescriptorType) and hasattr(obj, name):
                    yield name, getattr(obj, name)


def forbidden(
    roots: Mapping[str, object], types: tuple[type[object], ...]
) -> Iterator[str]:
    pending = deque(roots.items())
    seen: set[int] = set()
    while pending:
        path, obj = pending.popleft()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, types):
            yield f"{path} -> {obj.__class__.__name__}"
            continue
        pending.extend((f"{path}.{name}", value) for name, value in references(obj))


def check(sim: Simulation) -> None:
    w = sim.world
    (s,) = sim.execution.solvers
    controllers = (Simulation, type(s), type(sim.execution))
    problems = list(
        forbidden(
            {
                "rod": w.rod,
                "flow": w.flow,
                "particles": w.mpm,
                "world": w,
                "assembly": s.assembly,
                "grid": s.mpm_assembly,
                "dat": s.dat,
            },
            controllers + (type(s.pcg),),
        )
    )
    problems.extend(forbidden({"pcg": s.pcg}, controllers + (type(w),)))
    assert not problems, "\n".join(problems)


def graph_storage(sim: Simulation) -> list[tuple[int, int, int]]:
    # Allocation IDs detect address recycling without keeping the buffers alive.
    data = sim.execution.solvers[0].assembly.data
    bindings: list[tuple[int, int, int]] = []
    for tensor in (
        sim.execution.batch_status,
        data.rows,
        data.forces,
        getattr(data, "active", None),
    ):
        if tensor is None or not tensor.numel():
            continue
        pointer = tensor.data_ptr()
        code, base, length = driver.cuMemGetAddressRange(pointer)
        assert code == driver.CUresult.CUDA_SUCCESS
        size = tensor.numel() * tensor.element_size()
        assert int(base) <= pointer <= int(base) + length - size
        code, key = driver.cuPointerGetAttribute(
            driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_BUFFER_ID, pointer
        )
        assert code == driver.CUresult.CUDA_SUCCESS
        bindings.append((pointer, size, int(key)))
    return bindings


def replay(owner: Simulation | CudaRod) -> None:
    sim = owner if isinstance(owner, Simulation) else owner.simulation
    assert sim is not None
    storage = graph_storage(sim)
    owner.step()
    assert graph_storage(sim) == storage
    check(sim)


@pytest.mark.parametrize("scene", [mixed, solids])
def test_ownership(scene: Callable[[], SceneCfg]):
    config = scene()
    if config.obstacles:
        config.obstacles = (box(mode="static"),)
    cfg = SimulationCfg(dt=0.002 if config.fluids else 0.001)
    model = config.to_model(cfg)
    sim, peer = Simulation(model, cfg=cfg), Simulation(model, cfg=cfg)
    if model.strands:
        sim.world.set_forces([0, 0, 0.001], material="rod")
    assert sim.mpm is not None and peer.mpm is not None and model.assets is not None
    assert sim.mpm.x.data_ptr() != peer.mpm.x.data_ptr()
    initial = {name: peer.positions(name) for name in model.assets}
    sim.enable_graph()
    replay(sim)
    replay(sim)
    check(sim)
    for name, before in initial.items():
        np.testing.assert_array_equal(peer.positions(name), before)


def test_standalone_controller_stays_outside_world():
    strand = pinned_strand()
    rod = CudaRod(strand, 0.002, contact=True)
    load = np.zeros_like(strand.x)
    load[10, 0] = 0.01
    rod.set_load(forces=load, torques=load * 0.01, gravity=0)
    mass = rod.mass.sum()
    replay(rod)
    assert rod.rods[0].pinned[0]
    np.testing.assert_allclose(rod.forces.sum(0), load.sum(0))
    np.testing.assert_allclose(rod.torques.sum(0), load.sum(0) * 0.01)
    assert rod.mass.sum() == pytest.approx(mass)
    replay(rod)
    rod.download()
    assert np.isfinite(rod.fit_error)


def test_mesh_ownership():
    sim = make(n=1)
    sim.step()
    check(sim)
