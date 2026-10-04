"""Attribute saved grasp stretch to the measured per-vertex DAT fractions."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from numpy.polynomial import polynomial as poly

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def coplanarity(x, delta):
    """Cubic determinant for synchronous linear motion of four points."""
    v = [np.stack([x[k] - x[0], delta[k] - delta[0]]) for k in (1, 2, 3)]
    result = np.zeros(4)
    for a, b, c, sign in (
        (0, 1, 2, 1),
        (1, 2, 0, 1),
        (2, 0, 1, 1),
        (0, 2, 1, -1),
        (2, 1, 0, -1),
        (1, 0, 2, -1),
    ):
        term = poly.polymul(poly.polymul(v[0][:, a], v[1][:, b]), v[2][:, c])
        result[: len(term)] += sign * term
    for t in np.linspace(0, 1, 9):
        z = x + t * delta
        np.testing.assert_allclose(
            poly.polyval(t, result), np.linalg.det(z[1:] - z[0]), atol=1e-10
        )
    return result


def limiter(data, prefix, vertex):
    q = data[prefix + "_anchor0"].astype(float)
    delta = data[prefix + "_trial"].astype(float) - q
    pairs = data[prefix + "_dat_pairs"].copy()
    pairs[:, 1:] = data["storage_order"][pairs[:, 1:]]
    idx, endpoint = np.where(pairs[:, 1:] == vertex)
    pairs = pairs[idx]
    ge = data[prefix + "_dat_geometry"][idx].astype(float)
    n = ge[:, :3]
    projection = np.einsum("ij,ikj->ik", n, delta[pairs[:, 1:]])
    kind = pairs[:, 0]
    a = np.where(
        kind == 0,
        np.maximum(-projection[:, 0], 0),
        np.maximum(-projection[:, :2].min(1), 0),
    )
    b = np.where(
        kind == 0,
        np.maximum(projection[:, 1:].max(1), 0),
        np.maximum(projection[:, 2:].max(1), 0),
    )
    plane = (
        ge[:, 3:6]
        + ge[:, 6:9]
        * np.clip(
            np.divide(b, a + b, out=np.full_like(b, 0.5), where=a + b != 0), 0.05, 0.95
        )[:, None]
    )
    plane[ge[:, 9] != 0] = ge[ge[:, 9] != 0, 3:6]
    den = n @ delta[vertex]
    numerator = np.einsum("ij,ij->i", n, plane - q[vertex])
    t = np.divide(numerator, den, out=np.full_like(den, np.inf), where=den != 0)
    dummy = (
        np.where(np.where(kind == 0, endpoint == 0, endpoint < 2), a == 0, b == 0)
        | (abs(den) < 1e-6)
        | (t < -1e-8)
        | (t > 1 + np.where(kind == 0, 1e-8, 1e-6))
    ) & (ge[:, 9] == 0)
    eps, gamma = data["dat_eps_gamma"]
    factor = np.where(
        (~dummy) & (abs(den) >= eps) & (t >= 0),
        np.clip(np.minimum(t * gamma, t - 0.001), 0, 1),
        1,
    )
    j = factor.argmin()
    ids = pairs[j, 1:]
    coefficients = coplanarity(q[ids], delta[ids])
    roots = poly.polyroots(coefficients)
    # A nonzero cubic with no real root in [0,1] excludes zero-thickness
    # intersection of this particular moving pair. It is not mesh CCD.
    no_coplanarity = bool(
        np.any(coefficients != 0)
        and not any(abs(r.imag) < 1e-7 and 0 <= r.real <= 1 for r in roots)
    )
    measured = float(data[prefix + "_factors"][vertex])
    np.testing.assert_allclose(factor[j], measured, atol=2e-5, rtol=1e-4)
    return dict(
        vertex=vertex,
        pair=pairs[j].tolist(),
        gpu_factor=measured,
        reconstructed_factor=float(factor[j]),
        normal=n[j].tolist(),
        reference_separation_mm=float(np.linalg.norm(ge[j, 6:9]) * 10),
        proposed_displacements_mm=(delta[ids] * 10).tolist(),
        cubic_coefficients=coefficients.tolist(),
        coplanarity_roots=[[float(r.real), float(r.imag)] for r in roots],
        no_pair_coplanarity_in_unit_interval=no_coplanarity,
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("directory", type=Path)
    a = ap.parse_args()
    data = np.load(a.directory / "stretch-probe.npz")
    trajectory = np.load(a.directory / "trajectory.npz")
    rows = json.loads((a.directory / "stretch-probe.json").read_text())
    evidence = {}
    for frame, outer, vertex in (
        (128, 20, 380),
        (129, 20, 380),
        (131, 20, 306),
        (151, 20, 380),
    ):
        prefix = f"f{frame}_o{outer}"
        item = limiter(data, prefix, vertex)
        ids = data[prefix + "_contact_ids"]
        ids = np.where(ids >= 0, data["storage_order"][np.maximum(ids, 0)], -1)
        weights = np.sum(data[prefix + "_contact_weights"] * (ids == vertex), axis=1)
        item["entry_contact_force_N"] = (
            np.sum(data[prefix + "_contact_gpu"][:, :3] * weights[:, None], axis=0)
            / 100
        ).tolist()
        item["entry_rhs_N"] = (data[prefix + "_rhs"][vertex] / 100).tolist()
        item["entry_linear_rhs_l2_N"] = float(
            np.linalg.norm(data[prefix + "_rhs"]) / 100
        )
        item["final_linear_residual_l2_N"] = float(
            np.linalg.norm(data[prefix + "_linear_residual"]) / 100
        )
        evidence[prefix] = item
    evidence["scope"] = (
        "Same input and unchanged solver; all replayed frame endpoints bitwise match. Individual-pair cubic checks exclude zero-thickness intersection only, not finite clearance or whole-mesh collisions. No production changes."
    )
    (a.directory / "stretch-attribution.json").write_text(
        json.dumps(evidence, indent=2) + "\n"
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), constrained_layout=True)
    for key, label, color in (
        ("q", "Committed anchor", "#c64737"),
        ("trial", "Trial", "#2868ab"),
    ):
        length = (
            np.linalg.norm(
                trajectory[key][:, 379].astype(float) - trajectory[key][:, 380], axis=1
            )
            * 10
        )
        axes[0].plot(
            np.arange(120, 166), length[120:166], label=label, color=color, lw=2
        )
    axes[0].axvline(151, color=".7", ls=":")
    frame_rows = [r for r in rows if r["frame"] == 151]
    for key, label, color in (
        ("anchor", "After DAT", "#c64737"),
        ("trial", "Trial target", "#2868ab"),
    ):
        axes[1].plot(
            [r["outer"] for r in frame_rows],
            [r[key]["edge_379_380"] * 5 for r in frame_rows],
            label=label,
            color=color,
            lw=2,
        )
    for ax in axes:
        ax.axhline(5, color=".3", ls="--", label="Rest length: 5 mm")
        ax.set_ylabel("Length of cloth edge 379-380 (mm)")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=9)
    axes[0].set(xlabel="Frame", title="Local stretch accumulates across frames")
    axes[1].set(
        xlabel="Outer (0 = prediction DAT)",
        title="Frame 151: trial shortens, anchor stretches",
    )
    fig.savefig(a.directory / "stretch-attribution.png", dpi=170)
    plt.close(fig)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
