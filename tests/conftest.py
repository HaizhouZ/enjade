"""All unit tests must run against the prebuilt native library."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True, scope="session")
def precompiled_only():
    from cutlass import cute
    from cutlass.base_dsl.dsl import BaseDSL

    def reject_jit(*args, **kwargs):
        pytest.fail("Runtime CuTe compilation is forbidden. Build the AOT inventory first.")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cute, "compile", reject_jit)
        patch.setattr(BaseDSL, "compile_and_cache", reject_jit)
        patch.setattr(BaseDSL, "compile_and_jit", reject_jit)
        yield


@pytest.fixture
def mpm_scenes(monkeypatch):
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import mpm_scenes

    return mpm_scenes
