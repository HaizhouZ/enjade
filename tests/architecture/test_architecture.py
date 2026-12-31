"""CPU-only checks. Run this file directly to print the repository inventory."""

import ast
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src/enjade"
POLICY = "enjade.core.budget"
RUNTIME = "enjade.backend.runtime"

# Only these operations create unmanaged resources. A supplied stream handle
# borrows the caller's stream. Conditional streams live inside a capture.
OWNERS: dict[str, set[str]] = {
    "enjade.api.world.World": {"api.simulation.Simulation.__init__"},
    "cutlass.cute.compile": set(),
    "ctypes.CDLL": {
        "backend.aot.library.load_support",
        "interactions.contact.global_ccd.accd_entry",
    },
    "cutlass.runtime.load_module": {"backend.aot.library.Library.__init__"},
    RUNTIME + ".Stream": {"api.bindings.rebuild_solver", "api.viewer.Viewer.__init__"},
    RUNTIME + ".Graph": {
        "api.device_run.DeviceRunAlgo.__init__",
        "execution.episode.ArticulationReset._bind_projection",
        "execution.contact_wrench.ContactWrench.__init__",
        "api.fluid.STFLIP.bind_step",
        "solver.hybrid_dat.bounded_admission.AdmissionGraph.solve",
    },
}


class Audit(ast.NodeVisitor):
    def __init__(self, module: str, package: str) -> None:
        self.module = module
        self.package = package
        self.aliases: dict[str, str] = {}
        self.function = ""
        self.scope = ""
        self.edges: set[str] = set()
        self.errors: list[str] = []

    def error(self, node: ast.stmt | ast.expr, reason: str) -> None:
        message = f"{self.module}:{node.lineno} {reason}"
        if message not in self.errors:
            self.errors.append(message)

    def dependency(self, node: ast.stmt | ast.expr, target: str) -> None:
        root = target.split(".")[0]
        if (
            self.module in {"enjade.core.state", POLICY}
            and root not in sys.stdlib_module_names
        ):
            self.error(node, f"host policy must use stdlib only ({target})")
        if root != "enjade":
            return
        self.edges.add(target)
        if target == "enjade" and self.module != "enjade":
            self.error(node, "internal modules must import the defining module")

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            self.dependency(node, item.name)
            name = item.name.split(".")[0]
            self.aliases[item.asname or name] = item.name if item.asname else name

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = resolve_name("." * node.level + (node.module or ""), self.package)
        for item in node.names:
            if item.name == "*":
                self.error(node, "wildcard hides import ownership")
            target = base + "." + item.name
            self.aliases[item.asname or item.name] = target
            if base == "enjade" and item.name not in {
                "model",
                "contact",
                "solver",
                "assembly",
                "common",
                "aot",
            }:
                self.error(node, "internal modules must import the defining module")
            self.dependency(node, target)

    def name(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return self.name(node.value) + "." + node.attr
        return ""

    def visit_If(self, node: ast.If) -> None:
        if self.name(node.test) in {"typing.TYPE_CHECKING", "TYPE_CHECKING"}:
            for statement in node.orelse:
                self.visit(statement)
        else:
            self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        previous = self.scope, self.aliases
        self.scope, self.aliases = self.scope + node.name + ".", self.aliases.copy()
        self.generic_visit(node)
        self.scope, self.aliases = previous

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        previous = self.function, self.aliases
        self.function, self.aliases = self.scope + node.name, self.aliases.copy()
        self.generic_visit(node)
        self.function, self.aliases = previous

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node: ast.Assign) -> None:
        value = self.name(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name) and value:
                self.aliases[target.id] = value
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (
            isinstance(node.ctx, (ast.Store, ast.Del))
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "worlds"
        ):
            self.error(node, "keep World resident")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.attr == "mesh_budget" and (self.module, self.function) != (
                "enjade.execution.scheduler.execution",
                "Execution.__init__",
            ):
                self.error(node, "Execution owns World.mesh_budget")
            if node.attr in {
                "_solvers",
                "solvers",
                "execution",
                "batch_streams",
                "batch_status",
                "runtime_batches",
            } and (
                self.module,
                self.function,
            ) != ("enjade.api.bindings", "rebuild_solver"):
                self.error(node, "rebuild_solver owns batch publication")
        # PCG uses hardware residency to size cooperative shared-memory caches.
        if node.attr == "multi_processor_count" and self.module not in {
            POLICY,
            "enjade.solver.pcg.pcg_step",
        }:
            self.error(node, "compute worker limits in MeshBudget")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        op = self.name(node.func)
        owner = self.module.removeprefix("enjade.") + "." + self.function
        borrowed = (
            owner == "execution.contact_wrench.ContactWrench.refresh"
            and op == RUNTIME + ".Stream"
            and any(
                k.arg == "handle" and self.name(k.value) == "stream"
                for k in node.keywords
            )
        )
        if op in OWNERS and not borrowed and owner not in OWNERS[op]:
            self.error(node, f"{op} outside resource owner {owner}")
        if op == POLICY + ".MeshBudget" and self.module != POLICY:
            self.error(node, "use the World budget or MeshBudget.device")
        self.generic_visit(node)


def scan(package: Path) -> Iterator[tuple[Audit, int]]:
    for path in sorted(package.rglob("*.py")):
        parts = path.relative_to(package).with_suffix("").parts
        module = ".".join(("enjade", *parts)).removesuffix(".__init__")
        audit = Audit(
            module, module if path.stem == "__init__" else module.rpartition(".")[0]
        )
        source = path.read_text(encoding="utf8")
        audit.visit(ast.parse(source, filename=str(path)))
        yield audit, len(source.splitlines())


def test_host_rules_do_not_load_the_backend():
    for module in (POLICY, "enjade.core.state"):
        audit = Audit(module, module.rpartition(".")[0])
        audit.visit(ast.parse("import cutlass"))
        assert any("stdlib" in error for error in audit.errors)


def test_device_sources():
    # Device barrier bitcode and the optional external ACCD oracle are the
    # native boundaries. Host ABI files (.cc) contain no device implementations.
    sources = {
        p.relative_to(PACKAGE).as_posix()
        for p in PACKAGE.rglob("*")
        if p.suffix in {".cu", ".cuh"}
    }
    assert sources == {"backend/grid_sync.cu", "interactions/contact/libuipc_accd.cu"}


def test_production_contracts():
    subprocess.run(
        [sys.executable, "-m", "tach", "check", "--exact"], cwd=ROOT, check=True
    )

    audits = [audit for audit, _ in scan(PACKAGE)]
    errors = [error for audit in audits for error in audit.errors]
    assert not errors, "\n" + "\n".join(errors)


BYPASSES = [
    ("from enjade.solver import *", "wildcard"),
    ("from enjade import Simulation", "defining module"),
    ("import ctypes as ct\nload = ct.CDLL\nload(path)", "resource owner"),
    ("from cutlass import cute as c\nc.compile(fn)", "resource owner"),
    ("from ..backend import runtime as gpu\ngpu.Graph()", "resource owner"),
    ("from enjade.backend.runtime import Stream as S\nS()", "resource owner"),
    ("from cutlass.runtime import load_module as load\nload(path)", "resource owner"),
    ("sim.worlds[0] = candidate", "keep World resident"),
    (
        "from enjade.api.world import World\nsim.worlds = [World(model)]",
        "resource owner",
    ),
    ("sim.execution.batch_streams = []", "batch publication"),
    ("w.mesh_budget = budget", "Execution owns"),
    ("jobs = props.multi_processor_count", "MeshBudget"),
    ("from ..core.budget import MeshBudget as B\nB(80, 2048, 1)", "World budget"),
]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if metafunc.function is test_reject_bypass:
        metafunc.parametrize("source, reason", BYPASSES)


def test_reject_bypass(source: str, reason: str):
    audit = Audit("enjade.domains.new_domain", "enjade.domains")
    audit.visit(ast.parse(source))
    assert any(reason in error for error in audit.errors), audit.errors


def report(package: Path) -> None:
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    edges: Counter[tuple[str, str]] = Counter()
    errors: list[str] = []
    for audit, lines in scan(package):
        layer = audit.module.split(".")[1] if "." in audit.module else "api"
        counts[layer].update(files=1, lines=lines)
        errors.extend(audit.errors)
        for dependency in audit.edges:
            target = dependency.split(".")[1] if "." in dependency else "api"
            if target != layer:
                edges[layer, target] += 1
    print("# Production Python\n\n| Layer | Files | Lines |\n|---|---:|---:|")
    for layer, c in sorted(counts.items()):
        print(f"| {layer} | {c['files']} | {c['lines']} |")
    print("\nRuntime imports including deferred imports, excluding TYPE_CHECKING.")
    print(
        "Each edge counts distinct imported names per source module.\n\n```mermaid\nflowchart LR"
    )
    for (a, b), count in sorted(edges.items()):
        print(f"  {a} -->|{count}| {b}")
    print("```\n\n## Findings\n")
    print("\n".join("- " + e for e in errors) or "No structural violations.")
    print("\n## Working tree\n\n| Directory | Files | Text lines |\n|---|---:|---:|")
    totals: defaultdict[str, Counter[str]] = defaultdict(Counter)
    files = subprocess.check_output(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT
    )
    for name in set(files.decode().split("\0")):
        path = ROOT / name
        if path.is_file():
            data = path.read_bytes()
            folder = name.split("/")[0] if "/" in name else "."
            totals[folder].update(
                files=1, lines=0 if b"\0" in data else len(data.splitlines())
            )
    for folder, c in sorted(totals.items()):
        print(f"| {folder} | {c['files']} | {c['lines']} |")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Static contracts require assertions enabled")
    if sys.argv[1:] == ["--check"]:
        test_production_contracts()
        test_device_sources()
    else:
        report(Path(sys.argv[1]) if len(sys.argv) > 1 else PACKAGE)
