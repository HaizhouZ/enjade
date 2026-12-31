"""All unit tests must run against the prebuilt native library."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Never

import pytest

if TYPE_CHECKING:
    from xdist.remote import Producer
    from xdist.scheduler.loadscope import LoadScopeScheduling


@pytest.hookimpl(tryfirst=True)
def pytest_xdist_make_scheduler(
    config: pytest.Config, log: Producer
) -> LoadScopeScheduling:
    """The physical GPU has one process owner. CPU checks can run independently."""
    from xdist.scheduler.loadscope import LoadScopeScheduling

    class DeviceScope(LoadScopeScheduling):
        def _split_scope(self, nodeid: str) -> str:
            if nodeid.startswith(
                ("tests/architecture/", "tests/contracts/test_state.py")
            ):
                return super()._split_scope(nodeid)
            return "cuda"

    return DeviceScope(config, log)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--long",
        action="store_true",
        help="Extend topology sequences and GPU measurements",
    )
    parser.addoption(
        "--perf",
        action="store_true",
        help="Run GPU diagnostics and optional ENJADE_PERF_BASE comparison",
    )
    parser.addoption("--perf-out", type=Path, help="New directory for GPU measurements")


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    if collection_path.parent == Path(__file__).parent / "performance":
        return not config.getoption("--perf")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--perf"):
        # Paired workers need the GPU before the parent takes its lifetime lock.
        items.sort(key=lambda item: item.path.parent.name != "performance")


@pytest.fixture(autouse=True, scope="session")
def precompiled_only() -> Iterator[None]:
    from contracts.bindings import install
    from cutlass import cute
    from cutlass.base_dsl.dsl import BaseDSL

    def reject_jit(*args: object, **kwargs: object) -> Never:
        pytest.fail(
            "Runtime CuTe compilation is forbidden. Build the AOT inventory first."
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cute, "compile", reject_jit)
        patch.setattr(BaseDSL, "compile_and_cache", reject_jit)
        patch.setattr(BaseDSL, "compile_and_jit", reject_jit)
        install(patch)
        yield


@pytest.fixture
def force_transfer(monkeypatch: pytest.MonkeyPatch) -> Callable[[bool], None]:
    """Exercise both GPU reductions without adding a runtime policy switch."""
    from enjade.core.budget import MeshBudget, TransferInput

    def choose(binned: bool) -> None:
        def forced(_model: TransferInput) -> bool:
            return binned

        monkeypatch.setattr(MeshBudget, "bin_transfer", staticmethod(forced))

    return choose


@pytest.fixture(params=[False, True], ids=["scatter", "bins"])
def both_transfers(
    request: pytest.FixtureRequest, force_transfer: Callable[[bool], None]
) -> None:
    force_transfer(request.param)
