"""Construction and in-place edits share the same host validation rules."""
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from enjade.solver.settings import SolverComparison, SolverSettings, effective_settings


@given(st.booleans() | st.floats() | st.integers(max_value=0) | st.integers(min_value=2**31))
@example(float("nan"))
@example(2**31)
def test_invalid_iterations(value):
    for field in ("inner", "dat_max_passes"):
        with pytest.raises(ValueError, match=field):
            SolverSettings(**{field: value})


@pytest.mark.parametrize("change", [
    *[{f.name: 1} for f in fields(SolverSettings) if type(f.default) is bool],
    dict(inner=0), dict(inner_rtol=1.), dict(inner_rtol=True),
    dict(outer_speed=float("nan")), dict(outer_speed=-1),
    dict(linesearch_method="invalid"), dict(cloth_final_lp="unit"),
    dict(pcg_neighbors=9), dict(pcg_radius=4), dict(pcg_radius=True),
    dict(pcg_radius=2, pcg_neighbors=7), dict(pcg_radius=1, coarse_modes=2),
])
def test_rejected_edits(change):
    with pytest.raises(ValueError):
        SolverSettings(**change)
    change = change.copy()
    field, value = change.popitem()
    original = SolverSettings(**change)
    settings = replace(original)
    with pytest.raises(ValueError):
        setattr(settings, field, value)
    assert settings == original


def test_mesh_preset():
    s = SolverSettings.mesh_hybrid()
    assert (s.inner, s.dat_max_passes, s.hybrid_dat_coordinates) == (10, 8, "unit")
    assert s.joint_dat and s.point_dat and s.linesearch and s.affine_bodies
    assert s.comparison == SolverComparison()
    assert (s.linesearch_method, s.cloth_final_lp) == ("endpoint", "scalar")
    edited = SolverSettings.mesh_hybrid(linesearch_method="integral", cloth_final_lp="component")
    assert (edited.linesearch_method, edited.cloth_final_lp) == ("integral", "component")
    with pytest.raises(ValueError):
        s.joint_dat = False
    assert s.joint_dat
    for kwargs in (dict(coordinates=None), dict(comparison=SolverComparison(global_ccd=True))):
        with pytest.raises(ValueError):
            SolverSettings.mesh_hybrid(**kwargs)
    for removed in ("accelerate", "coupled_contact"):
        with pytest.raises(TypeError):
            SolverSettings(**{removed: False})


@pytest.mark.parametrize("mode", [None, "dynamic", "kinematic", "static"])
@pytest.mark.parametrize("ground", [False, True])
def test_cloth_dat_selection(mode, ground):
    model = SimpleNamespace(
        mpm=None, analytic_collision=False, joints=[], soft_vertex_count=3,
        contact=SimpleNamespace(self_contact=True), bodies=[SimpleNamespace(mode=mode)] if mode else [],
        data=SimpleNamespace(tri_indices=[0], dat_group=None),
        planes=np.array([[0., 0., 1., 0.]]) if ground else [],
    )
    worlds = [SimpleNamespace(model=model)]
    defaults = SolverSettings()
    cfg = effective_settings(worlds, defaults)
    assert cfg.hybrid_dat_coordinates == (None if mode not in (None, "static") else "unit")
    assert defaults.hybrid_dat_coordinates == "auto" and cfg.dat_max_passes == 8 and not cfg.point_dat
    for other in (SolverSettings(hybrid_dat_coordinates=None, dat_max_passes=2),
                  SolverSettings(comparison=SolverComparison(global_ccd=True))):
        assert effective_settings(worlds, other).hybrid_dat_coordinates is None
