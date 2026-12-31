"""Dry-bed dam break and finite-duration round water jets in SI units."""

from typing import NotRequired, TypedDict

import numpy as np
import numpy.typing as npt


class WaterMetadata(TypedDict):
    case: str
    box: list[float]
    dp: float
    fps: int
    frames: int
    speed: float
    level: float
    outlet: float
    n_pool: int
    step_hz: NotRequired[int]


def block(extents, dp):
    counts = np.rint(np.array(extents) / dp).astype(int)
    return (np.indices(counts).reshape(3, -1).T + 0.5) * dp


def setup(
    case: str, fine: bool = False
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], WaterMetadata]:
    dam = case == "dam"
    if dam:
        dp = 0.01 if fine else 0.0125
        # Lobovsky et al. (2014), H=300 mm, mirrored, instant gate removal.
        box = [1.61, 0.15, 1.0]
        q = block([0.60, 0.15, 0.30], dp)
        jet = np.empty((0, 3))
        speed, level, outlet, fps, frames = 0, 0.30, 0, 60, 72
    elif case == "twin":
        # Two 18 mm round jets with a 90 degree included angle.
        dp = 0.0015 if fine else 0.00225
        box = [0.396, 0.396, 0.396]
        speed, level, outlet, fps, frames = 4.0, 0.0, 0.216, 400, 44
        c = block([0.018, 0.018, 0.144], dp) - [0.009, 0.009, 0.0]
        c = c[np.linalg.norm(c[:, :2], axis=1) < 0.009]
        c = np.repeat(c[np.argsort(c[:, 2], kind="stable")], 2, axis=0)
        sign = np.tile([-1.0, 1.0], len(c) // 2)
        d = np.column_stack([sign, 0 * sign, np.ones_like(sign)]) / np.sqrt(2.0)
        transverse = np.column_stack([sign, 0 * sign, -np.ones_like(sign)]) / np.sqrt(
            2.0
        )
        jet = (
            np.array([0.198, 0.198, outlet])
            + d * (c[:, 2:] + 0.054 * np.sqrt(2.0))
            + transverse * c[:, :1]
        )
        jet[:, 1] += c[:, 1]
        q = np.empty((0, 3))
    else:
        dp = 0.003 if fine else 0.004
        box = [0.216, 0.216, 0.408]
        level = 0 if case == "dry" else 0.024
        outlet = 0.096 + level
        q = block([*box[:2], level], dp)
        speed = 1 if case == "slow" else 4
        jet = block([0.024, 0.024, 0.192], dp) - [0.012, 0.012, 0]
        jet = jet[np.linalg.norm(jet[:, :2], axis=1) < 0.012]
        jet = jet[np.argsort(jet[:, 2], kind="stable")] + [0.108, 0.108, outlet]
        fps, frames = 200, 64
    p = np.vstack((q, jet))
    v = np.zeros_like(p)
    v[len(q) :, 2] = -speed
    if case == "twin":
        v = -speed * d
    return (
        p,
        v,
        {
            "case": case,
            "box": box,
            "dp": dp,
            "fps": fps,
            "frames": frames,
            "speed": speed,
            "level": level,
            "outlet": outlet,
            "n_pool": len(q),
        },
    )


def feed_distance(
    p: npt.NDArray[np.float64], v: npt.NDArray[np.float64], meta: WaterMetadata
) -> npt.NDArray[np.float64]:
    n = meta["n_pool"]
    if meta["case"] == "twin":
        # Axial distance upstream from each tilted exit plane.
        d = -v[n:] / meta["speed"]
        distance = ((p[n:] - [0.198, 0.198, meta["outlet"]]) * d).sum(
            1
        ) - 0.054 * np.sqrt(2.0)
        return np.round(distance, 10)
    return p[n:, 2] - meta["outlet"]


def step_schedule(meta: WaterMetadata, step_hz: int | None) -> int:
    """Keep the duration and original sample times when the step permits."""
    fps = meta["fps"]
    if step_hz is None:
        step_hz = fps * (8 if meta["case"] == "dam" else 5)
    if step_hz <= 0 or (meta["frames"] * step_hz) % fps:
        raise ValueError("Step rate must give a positive integral number of steps")
    # Never interpolate an impact between physical steps.
    sample_hz = fps if step_hz % fps == 0 else step_hz
    meta.update(
        frames=meta["frames"] * sample_hz // fps, fps=sample_hz, step_hz=step_hz
    )
    return step_hz // sample_hz
