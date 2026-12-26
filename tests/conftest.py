"""All unit tests must run against the prebuilt native library."""

from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--long", action="store_true", help="Extend topology sequences and GPU measurements")
    parser.addoption("--perf", action="store_true", help="Run GPU diagnostics and optional ENJADE_PERF_BASE comparison")
    parser.addoption("--perf-out", type=Path, help="New directory for GPU measurements")


def pytest_ignore_collect(collection_path, config):
    if collection_path.parent == Path(__file__).parent / "performance":
        return not config.getoption("--perf")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--perf"):
        # Paired workers need the GPU before the parent takes its lifetime lock.
        items.sort(key=lambda item: item.path.parent.name != "performance")


@pytest.fixture(autouse=True, scope="session")
def precompiled_only():
    from contracts.bindings import install
    from cutlass import cute
    from cutlass.base_dsl.dsl import BaseDSL

    def reject_jit(*args, **kwargs):
        pytest.fail("Runtime CuTe compilation is forbidden. Build the AOT inventory first.")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cute, "compile", reject_jit)
        patch.setattr(BaseDSL, "compile_and_cache", reject_jit)
        patch.setattr(BaseDSL, "compile_and_jit", reject_jit)
        install(patch)
        yield


@pytest.fixture
def mpm_scenes(monkeypatch):
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import mpm_scenes

    return mpm_scenes


@pytest.fixture
def force_transfer(monkeypatch):
    """Exercise both GPU reductions without adding a runtime policy switch."""
    from enjade.solver._schedule.policy import MeshBudget

    def choose(binned):
        monkeypatch.setattr(MeshBudget, "bin_transfer", staticmethod(lambda m: binned))

    return choose


@pytest.fixture(params=[False, True], ids=["scatter", "bins"])
def both_transfers(request, force_transfer):
    force_transfer(request.param)
