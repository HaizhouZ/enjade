"""Contracts for the host planner, runnable without a CUDA installation."""

from dataclasses import dataclass, field

import numpy as np
from hypothesis import example, given
from hypothesis import strategies as st

from enjade.core.budget import MeshBudget
from enjade.execution.settings import SolverSettings


@dataclass
class Particles:
    nodes: int


@dataclass
class Model:
    mpm: Particles | None = None


@dataclass
class World:
    n: int
    model: Model = field(default_factory=Model)
    tree_specs: list[tuple[int, int, tuple[int, ...]]] = field(default_factory=list)


@given(st.integers(1, 2**31 - 1))
def test_positive_int32_budgets(value: int) -> None:
    settings = SolverSettings(inner=np.int64(value), dat_max_passes=value)
    assert settings.inner == settings.dat_max_passes == value


@given(
    st.integers(1, 256),
    st.integers(1, 4096),
    st.integers(1, 10**6),
    st.integers(0, 10**6),
)
@example(188, 1, 256 * 128, 0)
@example(24, 4096, 17, 300000)
def test_grid_reserve_does_not_change_contact_work(
    sms: int, width: int, vertices: int, reserve: int
) -> None:
    budget = MeshBudget(sms, 1536, width)
    world = World(n=vertices)
    grid = budget.contact_grid(world)
    assert grid == min((vertices + 127) // 128, budget.share)
    world.n += reserve
    world.model.mpm = Particles(nodes=reserve)
    assert budget.contact_grid(world) == grid


def test_mesh_budget_tracks_device_and_query_pressure() -> None:
    # Fixed topology, simulated device capacities. Query parallelism scales
    # through the four compiled specializations, even without a shared table.
    budget = MeshBudget(128, 1536, 1)
    assert [budget.frontier(20000, q, None)[1] for q in (768, 1536, 3072, 6144)] == [
        8,
        4,
        2,
        1,
    ]
    world = World(n=191 * 128)
    assert budget.page_grids(world) is None
    many = MeshBudget(128, 1536, 8)
    assert many.share == budget.share // 8
    tiny = World(n=16 * 128, model=world.model)
    assert many.direct_search(tiny) and many.page_grids(tiny) is None
    assert not budget.direct_search(tiny) and not many.direct_search(world)
    assert many.page_grids(world) == (96, 191)
    world.n = 256 * 128
    assert many.page_grids(world) == (128, many.share)
    world.n = 512 * 128
    assert many.page_grids(world) is None
    assert many.frontier(20000, 768, None)[1] == 1
    assert many.supports_grid(512, 512)
    assert not many.supports_grid(511, 512)
    assert not many.supports_grid(513, 512)
