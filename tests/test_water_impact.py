"""Small independent checks of the water-impact experiments."""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest


def test_water_step_schedule(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        sys, "path", [str(Path(__file__).resolve().parents[1] / "examples"), *sys.path]
    )
    importlib.invalidate_caches()
    from water_impact import setup, step_schedule

    for case, default, rates in [
        ("dam", 480, [60, 120, 240, 480]),
        ("fast", 1000, [100, 250, 500, 600]),
        ("twin", 2000, [100, 200, 400, 1000]),
    ]:
        _, _, initial = setup(case)
        for rate in [None, *rates]:
            meta = initial.copy()
            sub = step_schedule(meta, rate)
            assert sub * meta["fps"] == (rate or default)
            assert meta["frames"] * initial["fps"] == initial["frames"] * meta["fps"]
            if rate is None:
                assert meta["fps"] == initial["fps"]
    with pytest.raises(ValueError):
        step_schedule(initial.copy(), 250)
    with pytest.raises(ValueError):
        step_schedule(initial.copy(), 0)


def test_inlet_geometry(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        sys, "path", [str(Path(__file__).resolve().parents[1] / "examples"), *sys.path]
    )
    importlib.invalidate_caches()
    from water_impact import feed_distance, setup

    for case in ("dam", "fast", "slow", "dry", "twin"):
        for fine in (False, True):
            x, v, m = setup(case, fine)
            n = m["n_pool"]
            assert np.all((x > 0) & (x < m["box"]))
            assert not v[:n].any()
            if case == "dam":
                assert n * m["dp"] ** 3 == pytest.approx(0.60 * 0.15 * 0.30)
                continue
            z = feed_distance(x, v, m)
            assert np.all(np.diff(z) >= 0)
            assert z[0] == pytest.approx(0.5 * m["dp"])
            assert z[-1] + z[0] == pytest.approx(0.144 if case == "twin" else 0.192)
            np.testing.assert_allclose(np.linalg.norm(v[n:], axis=1), m["speed"])
            if case == "twin":
                assert v[:, 0].sum() == pytest.approx(0, abs=1e-9)
            else:
                np.testing.assert_allclose(x[n:, 2] - z, m["outlet"])


def test_distinguish_detachment_from_wall_and_single_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]
    )
    importlib.invalidate_caches()
    from water_impact_report import analyze

    m = {
        "box": [0.216, 0.216, 0.408],
        "case": "dry",
        "fps": 200,
        "dp": 0.003,
        "level": 0,
    }
    (tmp_path / "run.json").write_text(json.dumps(m))
    (tmp_path / "report.json").write_text("{}")
    # Three samples close together, then on a wall, then detached briefly.
    frames = np.tile([0.10, 0.10, 0.001], (6, 20, 1))
    frames[:, :3, :] = [0.05, 0.05, 0.02]
    frames[:, :3, 1] += np.arange(3) * 0.003
    frames[3:5, :3, 0] = 0.0015
    np.savez(tmp_path / "samples.npz", q=frames)
    stats, _, marked = analyze(tmp_path)
    assert "frames_with_fragments" in stats
    assert stats["frames_with_fragments"] == 3
    assert marked[:3, :3].all()
    assert not marked[3:].any()


def test_stflip_pour_fixture_without_mpm(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("trimesh")
    pytest.importorskip("yourdfpy")
    monkeypatch.setattr(
        sys, "path", [str(Path(__file__).resolve().parents[1] / "examples"), *sys.path]
    )
    importlib.invalidate_caches()
    import franka_pour

    def reject_mpm(*args: object, **kwargs: object) -> None:
        pytest.fail("ST-FLIP fixture allocated an MPM solver")

    monkeypatch.setattr("enjade.domains.mpm.particles.MPMAlgo.__init__", reject_mpm)
    p, joints, bodies, controls, meta = franka_pour.make_scene(refine=2)
    assert p.shape == (4576, 3) and p.dtype == np.float32
    assert meta["initial_liquid_ml"] == pytest.approx(123.552)
    assert controls.shape == (261, 9)
    assert len(joints) and len(bodies) == 13
