"""Diagnostic only: solve one captured 20x5 local system to a tight residual.

The reference direction is never committed. Run ends before final DAT at frame261.
"""

# ruff: noqa: E402
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_franka_fingers as comparison
import numpy as np
import torch

_original = comparison.install_dual_state_local_pcg


def install(sim, *args, **kwargs):
    result = _original(sim, *args, **kwargs)
    rf = sim.runtime_batches[0].compact_local.pcg
    base = rf.base
    n = sim.worlds[0].model.soft_vertex_count
    init, solve, step = rf.initialize, rf.solve, sim.step
    state = {"outer": 0, "active": False}

    def initialized(*a):
        init(*a)
        if state["active"]:
            state["rhs"] = rf.residual.clone()

    def solved():
        solve()
        if not state["active"]:
            return
        state["outer"] += 1
        if state["outer"] != 20:
            return
        out = Path(sys.argv[sys.argv.index("--output") + 1])
        rhs = state["rhs"][:, :, 0].double()
        original = rf.displacement[:, :, 0].double().clone()
        q = rf.values["AllQ"].view(-1, 3).cpu().numpy().copy()
        packed = base.inverse[:, :, 0].double()
        idx = torch.tensor([[0, 1, 2], [1, 3, 4], [2, 4, 5]], device="cuda")
        inv = packed[:n, idx]
        bi = base.body_inverse[:, :, :, 0].double()

        def precondition(r):
            return torch.cat(
                (
                    torch.einsum("nij,nj->ni", inv, r[:n]),
                    torch.einsum("bij,bj->bi", bi, r[n:].reshape(-1, 6)).reshape(-1, 3),
                )
            )

        def apply(x):
            base.direction[:, :, 0].copy_(x)
            base.matrix_action(reduce=False)
            return base.action[:, :, 0].double().clone()

        x = original.clone()
        initial = rhs - apply(x)
        trace = []
        for restart in range(10):
            r = rhs - apply(x)
            z = precondition(r)
            p = z.clone()
            rho = (r * z).sum()
            for it in range(50):
                ap = apply(p)
                denom = (p * ap).sum()
                if denom.item() <= 0:
                    break
                alpha = rho / denom
                x += alpha * p
                r -= alpha * ap
                z = precondition(r)
                next_rho = (r * z).sum()
                p = z + (next_rho / rho) * p
                rho = next_rho
            true = rhs - apply(x)
            trace.append(
                [
                    50 * (restart + 1),
                    true.norm().item(),
                    true[:n].norm().item(),
                    rho.item(),
                ]
            )
            if true.norm().item() < 1e-5:
                break
        # Diagnostic sparse direct oracle; never part of production timing/path.
        from scipy.sparse import csc_matrix
        from scipy.sparse.linalg import spsolve

        free = (
            torch.cat(
                (
                    torch.diagonal(inv, dim1=1, dim2=2).reshape(-1),
                    torch.diagonal(bi, dim1=1, dim2=2).reshape(-1),
                )
            )
            > 0
        )
        indices = free.nonzero().flatten()
        matrix = torch.empty((len(indices), len(indices)), device="cuda")
        unit = torch.zeros_like(rhs)
        for column, index in enumerate(indices.cpu().tolist()):
            unit.zero_()
            unit.reshape(-1)[index] = 1
            matrix[:, column].copy_(apply(unit).reshape(-1)[indices])
        cpu = matrix.cpu().numpy().astype(float)
        symmetry = np.linalg.norm(cpu - cpu.T) / np.linalg.norm(cpu)
        direct = torch.zeros_like(rhs)
        direct.reshape(-1)[indices] = torch.as_tensor(
            spsolve(csc_matrix(cpu), rhs.reshape(-1)[indices].cpu().numpy()),
            device="cuda",
        )
        true_direct = rhs - apply(direct)
        print(
            "Sparse direct oracle",
            "symmetry",
            symmetry,
            "relative residual",
            true_direct.norm().item() / rhs.norm().item(),
            "cloth residual",
            true_direct[:n].norm().item(),
            flush=True,
        )
        np.savez_compressed(
            out / "frozen-reference.npz",
            q=q,
            rhs=rhs.cpu().numpy(),
            displacement_5=original.cpu().numpy(),
            displacement_reference=x.cpu().numpy(),
            initial_true_residual=initial.cpu().numpy(),
            final_true_residual=(rhs - apply(x)).cpu().numpy(),
            trace=trace,
            displacement_direct=direct.cpu().numpy(),
            direct_true_residual=true_direct.cpu().numpy(),
            relative_symmetry_error=symmetry,
        )
        print("Frozen diagnostic convergence", trace, flush=True)
        raise RuntimeError("Intentional diagnostic stop: reference was not committed")

    def stepped():
        if round(sim.time * 120) == 260:
            sim.graph = None
            state["active"] = True
        return step()

    rf.initialize, rf.solve, sim.step = initialized, solved, stepped
    return result


if __name__ == "__main__":
    comparison.install_dual_state_local_pcg = install
    comparison.main()
