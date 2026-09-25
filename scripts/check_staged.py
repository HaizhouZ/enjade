# ruff: noqa: E402
"""Independent native component/branch checks for staged position reads."""

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from throughput import Work
from bench_staged import extra_for
from check_tile_branches import make as make_branches, ORACLE
from vertex_lab.fields import Field
from vertex_lab.kernels import SOURCE
from vertex_lab.tile_sweep import make_staged
from vertex_lab.tile_gather import prepare_gather, validate_gather


def check_formulas():
    """Normalize field/lookup plumbing and the two equivalent math intrinsics."""
    old = subprocess.check_output(
        ["git", "show", "f9c3e08:src/vertex_lab/tile_math.py"], text=True
    )
    new = Path("src/vertex_lab/tile_math.py").read_text()

    class Normalize(ast.NodeTransformer):
        def visit_If(self, node):
            if (
                isinstance(node.test, ast.BoolOp)
                and isinstance(node.test.op, ast.Or)
                and isinstance(node.test.values[0], ast.UnaryOp)
                and isinstance(node.test.values[0].operand, ast.Name)
                and node.test.values[0].operand.id == "symmetric"
            ):
                return self.generic_visit(
                    ast.Module(body=node.body, type_ignores=[])
                ).body
            # The explicit uncached oracle must remain exactly the original AST.
            if isinstance(node.test, ast.Name) and node.test.id in (
                "prepared",
                "contracted",
                "compact",
                "bind_scalars",
                "symmetric",
                "reuse_indices",
            ):
                return self.generic_visit(
                    ast.Module(body=node.orelse, type_ignores=[])
                ).body
            if (
                isinstance(node.test, ast.UnaryOp)
                and isinstance(node.test.op, ast.Not)
                and isinstance(node.test.operand, ast.Name)
                and node.test.operand.id in ("prepared", "compact")
            ):
                return self.generic_visit(
                    ast.Module(body=node.body, type_ignores=[])
                ).body
            return self.generic_visit(node)

        def visit_IfExp(self, node):
            if (
                isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "rest_soa"
            ):
                return self.visit(node.orelse)
            if isinstance(node.test, ast.Name) and node.test.id == "reuse_indices":
                return self.visit(node.orelse)
            return self.generic_visit(node)

        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "Field":
                return ast.Constant(getattr(Field, node.attr))
            return self.generic_visit(node)

        def visit_Call(self, node):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "packed_offset":
                return ast.Subscript(
                    value=node.args[0], slice=node.args[1], ctx=ast.Load()
                )
            if isinstance(node.func, ast.Name) and node.func.id == "corner_position":
                node.func.id = "position"
                node.args = node.args[2:]
            if isinstance(node.func, ast.Name) and node.func.id == "bound_scalar":
                return node.args[0]
            node.keywords = [
                k
                for k in node.keywords
                if k.arg
                not in ("static_layout", "compact", "bind_scalars", "symmetric")
            ]
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "T"
            ):
                if (
                    node.func.attr == "call_pure_extern"
                    and len(node.args) == 4
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value == "float32"
                    and isinstance(node.args[1], ast.Constant)
                ):
                    name = {"copysignf": "copysign", "atan2f": "atan2"}.get(
                        node.args[1].value
                    )
                    if name:
                        node.func.attr = name
                        node.args = node.args[2:]
            node.args = [
                a
                for a in node.args
                if not (
                    isinstance(a, ast.Name)
                    and a.id
                    in (
                        "lookup",
                        "contracted",
                        "compact",
                        "bind_scalars",
                        "symmetric",
                        "reuse_indices",
                        "rest_soa",
                        "rest_counts",
                        "element_positions",
                        "static_layout",
                    )
                )
            ]
            return node

        def visit_FunctionDef(self, node):
            while node.args.args and node.args.args[-1].arg in (
                "lookup",
                "prepared",
                "contracted",
                "compact",
                "bind_scalars",
                "symmetric",
                "reuse_indices",
                "rest_counts",
                "rest_soa",
                "element_positions",
                "static_layout",
            ):
                node.args.args.pop()
                node.args.defaults.pop()
            return self.generic_visit(node)

    def functions(text):
        tree = Normalize().visit(ast.parse(text))
        return {
            n.name: ast.dump(n)
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name
            not in (
                "position",
                "prior_membrane_metric",
                "corner_position",
                "packed_offset",
                "bound_scalar",
            )
        }

    assert functions(old) == functions(new), (
        "Numerical expressions changed beyond lookup/field names and equivalent math intrinsics"
    )
    return sorted(functions(new))


def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    formulas = check_formulas()
    works = [Work(path) for path in a.inputs]
    plans = [prepare_gather(w.a) for w in works]
    cap = max(p["gather"].shape[1] for p in plans)
    rows = []
    for wi, (w, plan) in enumerate(zip(works, plans)):
        validate_gather(plan, w.a)
        ex = extra_for(w, plan, cap)
        nc = len(w.a["contact_lam"])
        native = make_branches(w.n, nc, True, SOURCE + ORACLE)
        expected = torch.empty((nc, 4), dtype=torch.int32, device="cuda")
        oracle_path = a.inputs[wi].with_name("force-oracle.npz")
        oracle = dict(np.load(oracle_path)) if oracle_path.exists() else None
        for mode in a.modes:
            args = ex if mode != "direct" else [ex[0][:, :1].contiguous(), *ex[1:]]
            for kind in range(4) if oracle is not None else [3]:
                fn = make_staged(
                    w.n,
                    SOURCE,
                    mode="direct" if mode == "direct" else "retain",
                    shared_lookup=mode.endswith("-map"),
                    capacity=cap if mode != "direct" else 1,
                    fused=False,
                    diagnostic=kind,
                )
                for c in range(w.nc):
                    w.reset()
                    w.args[2].copy_(torch.as_tensor(w.a["trace_q"][c], device="cuda"))
                    args[-1].fill_(-1)
                    fn(*w.args, *args, c)
                    active = (
                        (w.a["particle_colors"] == c)
                        & ((w.a["particle_flags"] & 1) != 0)
                        & (w.a["particle_mass"] != 0)
                    )
                    row = dict(
                        frame=wi,
                        mode="direct" if mode == "direct" else "retain",
                        shared_lookup=mode.endswith("-map"),
                        kind=kind,
                        color=c,
                    )
                    if oracle is not None:
                        actual = args[-2].cpu().numpy()[active]
                        target = np.concatenate(
                            [
                                oracle[f"f_{c}"][:, kind],
                                oracle[f"h_{c}"][:, kind].reshape(-1, 9),
                            ],
                            axis=1,
                        )[active]
                        np.testing.assert_allclose(
                            actual[:, :3], target[:, :3], atol=1e-5, rtol=1e-4
                        )
                        np.testing.assert_allclose(
                            actual[:, 3:], target[:, 3:], atol=5e-3, rtol=1e-5
                        )
                        row.update(
                            force_N=float(abs(actual[:, :3] - target[:, :3]).max()),
                            hessian_N_per_m=float(
                                abs(actual[:, 3:] - target[:, 3:]).max()
                            ),
                        )
                    if kind == 3:
                        native(
                            w.args[0],
                            w.args[1],
                            w.args[2],
                            w.args[5],
                            w.args[6],
                            expected,
                        )
                        ref = expected.cpu().numpy()
                        got = args[-1].cpu().numpy().reshape(nc, 4, 4)
                        ids = w.a["contact_ids"]
                        selected = (ids >= 0) & active[np.maximum(ids, 0)]
                        np.testing.assert_array_equal(got[:, :, 0] != -1, selected)
                        target = np.broadcast_to(ref[:, None, :], got.shape)
                        np.testing.assert_array_equal(got[selected], target[selected])
                        row.update(
                            contact_incidence_rows=int(selected.sum()),
                            branch_disagreements=0,
                        )
                    rows.append(row)
                print("CHECKED", wi, mode, kind, flush=True)
    (a.output / "checks.json").write_text(
        json.dumps(dict(formulas_unchanged=formulas, checks=rows), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["direct", "retain", "retain-map"],
        default=["direct", "retain", "retain-map"],
    )
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
