"""Construction and in-place edits share the same host validation rules."""

from dataclasses import dataclass, field, fields, replace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from negative_helpers import expect_failure

from enjade.execution.settings import (
    SolverComparison,
    SolverSettings,
    effective_settings,
)


@given(
    st.booleans()
    | st.floats()
    | st.integers(max_value=0)
    | st.integers(min_value=2**31)
)
@example(float("nan"))
@example(2**31)
def test_invalid_iterations(value: bool | float) -> None:
    for field_name in ("inner", "dat_max_passes"):
        expect_failure(SolverSettings, ValueError, field_name, **{field_name: value})


@pytest.mark.parametrize(
    "change",
    [
        *[{f.name: 1} for f in fields(SolverSettings) if type(f.default) is bool],
        {"inner": 0},
        {"inner_rtol": 1.0},
        {"inner_rtol": True},
        {"outer_speed": float("nan")},
        {"outer_speed": -1},
        {"linesearch_method": "invalid"},
        {"cloth_final_lp": "unit"},
        {"pcg_neighbors": 9},
        {"pcg_radius": 4},
        {"pcg_radius": True},
        {"pcg_radius": 2, "pcg_neighbors": 7},
        {"pcg_radius": 1, "coarse_modes": 2},
    ],
)
def test_rejected_edits(change: dict[str, object]) -> None:
    expect_failure(SolverSettings, ValueError, None, **change)
    change = change.copy()
    field, value = change.popitem()
    if change:
        assert set(change) == {"pcg_radius"}
        radius = change["pcg_radius"]
        assert isinstance(radius, int) and not isinstance(radius, bool)
        original = SolverSettings(pcg_radius=radius)
    else:
        original = SolverSettings()
    settings = replace(original)
    with pytest.raises(ValueError):
        setattr(settings, field, value)
    assert settings == original


def test_mesh_preset() -> None:
    s = SolverSettings.mesh_hybrid()
    assert (s.inner, s.dat_max_passes, s.hybrid_dat_coordinates) == (10, 8, "unit")
    assert s.joint_dat and s.point_dat and s.linesearch and s.affine_bodies
    assert s.comparison == SolverComparison()
    assert (s.linesearch_method, s.cloth_final_lp) == ("endpoint", "scalar")
    edited = SolverSettings.mesh_hybrid(
        linesearch_method="integral", cloth_final_lp="component"
    )
    assert (edited.linesearch_method, edited.cloth_final_lp) == (
        "integral",
        "component",
    )
    with pytest.raises(ValueError):
        s.joint_dat = False
    assert s.joint_dat
    for kwargs in (
        {"coordinates": None},
        {"comparison": SolverComparison(global_ccd=True)},
    ):
        expect_failure(SolverSettings.mesh_hybrid, ValueError, None, **kwargs)
    for removed in ("accelerate", "coupled_contact"):
        expect_failure(SolverSettings, TypeError, None, **{removed: False})


@pytest.mark.parametrize("mode", [None, "dynamic", "kinematic", "static"])
@pytest.mark.parametrize("ground", [False, True])
def test_cloth_dat_selection(mode: str | None, ground: bool) -> None:
    @dataclass
    class Body:
        mode: str

    @dataclass
    class Contact:
        self_contact: bool = True

    @dataclass
    class Elements:
        tri_indices: tuple[int, ...] = (0,)
        dat_group: None = None

    @dataclass
    class Model:
        bodies: list[Body]
        planes: tuple[tuple[float, ...], ...]
        single_ground_plane: bool
        mpm: None = None
        mpm_point_pairs: bool = False
        analytic_collision: bool = False
        joints: tuple[()] = ()
        soft_vertex_count: int = 3
        contact: Contact = field(default_factory=Contact)
        data: Elements = field(default_factory=Elements)

        def collision_surfaces(self) -> tuple[tuple[int, ...], tuple[()]]:
            return self.data.tri_indices, ()

    @dataclass
    class World:
        model: Model

    model = Model(
        bodies=[Body(mode)] if mode else [],
        planes=((0.0, 0.0, 1.0, 0.0),) if ground else (),
        single_ground_plane=ground,
    )
    worlds = [World(model)]
    defaults = SolverSettings()
    cfg = effective_settings(worlds, defaults)
    assert cfg.hybrid_dat_coordinates == (
        None if mode not in (None, "static") else "unit"
    )
    assert (
        defaults.hybrid_dat_coordinates == "auto"
        and cfg.dat_max_passes == 8
        and not cfg.point_dat
    )
    for other in (
        SolverSettings(hybrid_dat_coordinates=None, dat_max_passes=2),
        SolverSettings(comparison=SolverComparison(global_ccd=True)),
    ):
        assert effective_settings(worlds, other).hybrid_dat_coordinates is None
