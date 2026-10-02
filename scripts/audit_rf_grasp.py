"""Discarded eager replays: RF versus five PCG actions on identical grasp systems.

Reuses the gravity audit's snapshot/replay harness. References use FP64 vector
arithmetic and the actual FP32 matrix-free GPU action, not a different matrix.
No reference displacement is published to physics.
"""

import numpy as np

import audit_gravity_convergence as audit


class ContributionObserver(audit.Observer):
    def __init__(self, *args):
        super().__init__(*args)
        if self.reference_iterations != 5:
            raise ValueError(
                "RF contribution comparison requires exactly five reference actions"
            )

    def record(self, stage, r=None):
        if stage == "assembled":
            self.history = audit.cpu(self.rf.history)[:, :, 0]
            packed = audit.cpu(self.base.inverse)[:, :, 0]
            self.inverse = packed[:, np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])]
            contacts = self.sim.worlds[0].contact_snapshot()
            ids = contacts["ids"]
            valid = (ids >= 0).all(axis=1)
            groups = self.group[np.maximum(ids, 0)]
            loaded = np.sum(contacts["lam"] * contacts["normals"], axis=1) > 1e-8
            cross = valid & loaded & (groups.min(1) == 0) & (groups.max(1) > 0)
            self.touching = np.zeros(len(self.group), dtype=bool)
            self.touching[ids[cross].reshape(-1)] = True
            self.touching &= self.cloth
            self.image = None
        elif stage == "rf_seed":
            self.image = audit.cpu(self.rf.image)[:, :, 0]
        return super().record(stage, r)

    def measure(self, vector):
        r = (
            audit.cpu(vector)[:, :, 0]
            if hasattr(vector, "detach")
            else np.asarray(vector)
        )
        result = super().measure(r)
        z = np.einsum("nij,nj->ni", self.inverse, r)
        result["all_l2_N"] = float(np.linalg.norm(r) / self.scale)
        result["r_M_r_J"] = float(np.sum(r * z) / self.scale**2)
        masks = {
            "cloth": self.cloth,
            "finger1": self.group == 1,
            "finger2": self.group == 2,
            "contact_cloth": self.touching,
            "free_cloth": self.cloth & ~self.touching,
        }
        for name, mask in masks.items():
            result[name + "_l2_N"] = float(np.linalg.norm(r[mask]) / self.scale)
            result[name + "_r_M_r_J"] = float(np.sum(r[mask] * z[mask]) / self.scale**2)
        en = float(np.linalg.norm(self.history))
        result["history_residual_projection_N"] = float(
            np.sum(self.history * r) / max(en, 1e-30) / self.scale
        )
        if self.image is not None:
            h = float(np.sum(self.history * self.image))
            result["remaining_history_model_decrease_J"] = (
                float(np.sum(self.history * r) ** 2 / (2 * h) / self.scale**2)
                if h > 0
                else 0.0
            )
        return result

    def probe_final(self):
        scratch = [
            self.base.direction,
            self.base.action,
            self.base.products,
            self.base.scalars,
        ]
        saved = [value.clone() for value in scratch]
        try:
            xrf = audit.cpu(self.base.displacement)[:, :, 0]
            arf = self.apply(xrf)
            true_rf = self.rhs - arf
            rf_row = self.record("true_linear_final", true_rf)
            rf_row["recurrence_error_l2_N"] = float(
                np.linalg.norm(true_rf - audit.cpu(self.base.residual)[:, :, 0])
                / self.scale
            )
            rf_row["model_decrease_J"] = float(
                np.sum(xrf * (self.rhs - 0.5 * arf)) / self.scale**2
            )
            curvature = float(np.sum(self.history * self.image))
            seed_drop = (
                float(np.sum(self.history * self.rhs) ** 2 / (2 * curvature))
                / self.scale**2
                if curvature > 0
                else 0.0
            )
            e2 = np.sum(self.history**2, axis=1)
            e2sum = max(float(e2.sum()), 1e-30)
            comparison = dict(
                frame=self.frame,
                outer=self.outer,
                rf=rf_row,
                seed_model_decrease_J=seed_drop,
                history_norm_fraction_cloth=float(e2[self.cloth].sum() / e2sum),
                history_norm_fraction_fingers=float(e2[~self.cloth].sum() / e2sum),
                history_norm_fraction_contact_cloth=float(
                    e2[self.touching].sum() / e2sum
                ),
            )
            r, x = self.rhs.copy(), np.zeros_like(self.rhs)
            z = np.einsum("nij,nj->ni", self.inverse, r)
            p, rho = z.copy(), float(np.sum(r * z))
            for iteration in range(1, 6):
                ap = self.apply(p)
                h = float(np.sum(p * ap))
                if rho <= 0 or h <= 0 or not np.isfinite(h):
                    comparison["reference_stopped_at"] = iteration
                    break
                alpha = rho / h
                x += alpha * p
                r -= alpha * ap
                if iteration in (4, 5):
                    ax = self.apply(x)
                    true = self.rhs - ax
                    measured = self.measure(true)
                    measured["model_decrease_J"] = float(
                        np.sum(x * (self.rhs - 0.5 * ax)) / self.scale**2
                    )
                    measured["recurrence_error_l2_N"] = float(
                        np.linalg.norm(r - true) / self.scale
                    )
                    comparison[f"no_rf_{iteration}"] = measured
                z = np.einsum("nij,nj->ni", self.inverse, r)
                newrho = float(np.sum(r * z))
                p = z + newrho / rho * p
                rho = newrho
            self.frozen.append(comparison)
        finally:
            for dst, value in zip(scratch, saved):
                dst.copy_(value)

    def endpoints(self):
        # Deliberately do not recompute post-AL forces. This audit compares only
        # the actual frozen systems from the replay, before the AL update.
        return {"scope": "Same frozen b, A, M at every outer; no endpoint force probe"}


if __name__ == "__main__":
    audit.main(
        observer_type=ContributionObserver,
        reference_iterations_default=5,
        caveats=[
            "Read-only diagnostic; no performance timing",
            "RF uses production FP32 kernels; reference uses FP64 recurrence with the same FP32 matrix action",
            "Every outer compares identical frozen b, A and block inverse",
            "Selected frames are discarded eager replays, not exact graph telemetry",
            "No post-AL endpoint force assembly; no production algorithm change",
            "Quadratic model decrease and residual norms do not certify grasp success",
        ],
    )
