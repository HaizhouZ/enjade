"""Independent FP64 checks on saved, frozen production-system probes."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from vertex_lab.model import Model

root = Path("results/motosim-migration")
sandwich = root / "cloth_sandwich"
model = Model.load(sandwich / "model.npz")
failed = np.load(sandwich / "diagnosis/failure.npz")
tri = model.data["tri_indices"].reshape(-1, 3)
x = failed["trial"][0, tri]
f = np.einsum(
    "eij,ejk->eik",
    np.stack((x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=-1),
    model.data["tri_poses"].reshape(-1, 2, 2),
)
aa = np.sum(f[:, :, 0] ** 2, axis=1)
bb = np.sum(f[:, :, 1] ** 2, axis=1)
ab = np.sum(f[:, :, 0] * f[:, :, 1], axis=1)
gram = aa * bb - ab * ab
cross_area = np.linalg.norm(
    np.cross(f[:, :, 0].astype(float), f[:, :, 1].astype(float)), axis=1
)
# This CPU FP32 witness reproduces cancellation; it is not asserted bitwise
# equal to fused GPU arithmetic. The operator below comes from actual GPU calls.
witness = int(gram.argmin())
operator = np.load(sandwich / "diagnosis/operator.npy")
blocks = []
for vertex in tri[witness]:
    h = operator[3 * vertex : 3 * vertex + 3, 3 * vertex : 3 * vertex + 3]
    blocks.append(
        dict(
            vertex=int(vertex),
            max_abs=float(abs(h).max()),
            symmetric_eigenvalues=np.linalg.eigvalsh((h + h.T) / 2).tolist(),
            inverse_max_abs=float(abs(failed["inverse"][vertex]).max()),
        )
    )
impact = np.load(sandwich / "diagnosis-frame11/failure.npz")
a = np.load(sandwich / "diagnosis-frame11/operator.npy")
h = (a + a.T) / 2
rhs = impact["rhs"].reshape(-1).astype(float)
approx = impact["displacement"].reshape(-1).astype(float)
soft_dofs = 3 * model.soft_vertex_count
approx[:soft_dofs] = impact["AllD"].reshape(-1)[:soft_dofs]
exact = np.linalg.solve(h, rhs)
eigen = np.linalg.eigvalsh(h)
solutions = {}
for name, step in [("pcg", approx), ("direct_fp64", exact)]:
    solutions[name] = dict(
        max_soft_displacement_m=float(
            np.linalg.norm(step[:soft_dofs].reshape(-1, 3), axis=1).max()
        ),
        residual_l2=float(np.linalg.norm(rhs - a @ step)),
        quadratic_change=float(0.5 * step @ h @ step - rhs @ step),
    )
floor = json.loads((root / "cloth_ground_box/diagnosis/stages.json").read_text())
result = dict(
    scope="diagnostic only; original saved models and 20x5 RF budgets, no parameter or solver changes",
    ground_first_frame=23,
    ground_accepts_below_plane=[
        v for v in floor if v["stage"] == "dat_accept" and v["accepted_z"] < 0
    ],
    failure=dict(
        frame=36,
        outer=2,
        stage="assembly",
        diagnostic=failed["diagnostic"].tolist(),
        triangle=witness,
        vertices=tri[witness].tolist(),
        gram_determinant_fp32=float(gram[witness]),
        cross_area_ratio_fp64=float(cross_area[witness]),
        blocks=blocks,
        rhs_max_abs=float(abs(failed["residual"]).max()),
    ),
    impact=dict(
        frame=11,
        outer=7,
        min_eigenvalue=float(eigen[0]),
        max_eigenvalue=float(eigen[-1]),
        relative_asymmetry=float(np.linalg.norm(a - a.T) / np.linalg.norm(a)),
        rhs_l2=float(np.linalg.norm(rhs)),
        solutions=solutions,
    ),
    limitations=[
        "FP64 direct solve certifies the frozen linear system only, not nonlinear descent or converged contact.",
        "The initial impact overshoot precedes floor penetration; missing floor DAT is not its sole cause.",
        "Changing cloth stiffness has not been tested and cannot be claimed to cure either implementation defect.",
    ],
)
(root / "diagnosis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
