"""CuTe native AOT export entry point, invoked only by CMake."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import astuple, dataclass, fields, replace
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, get_args

if TYPE_CHECKING:
    from enjade.backend.aot.bindings import (
        Export,
        Inventory,
        Manifest,
        Operation,
    )

from kCuteDSL.aot import AotCompiler, AotSpec
from kCuteDSL.config import KCuteConfig
from kCuteDSL.core import CuteKernel, KernelSpec

from enjade.backend.aot.library import native_pointer
from enjade.backend.device.spec import Addressable
from enjade.backend.math.spec import RealLike


def write_changed(path: Path, text: str) -> None:
    """Keep unchanged inputs' timestamps so CMake can reuse compiled outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)


@contextmanager
def native_launch_abi(launch: Callable[..., None]):
    """Resolve EnJade's stream protocol to the C ABI for this export only.

    CuTe 4.6's C header generator requires the concrete driver handle.
    """
    import cuda.bindings.driver as cuda
    import cutlass
    from kCuteDSL.types import CuteStreamLike, IndexLike

    function = inspect.unwrap(launch)
    signature = inspect.signature(function, eval_str=True)
    stream = signature.parameters["stream"]
    if stream.annotation is not CuteStreamLike or hasattr(function, "__signature__"):
        raise TypeError(f"Unsupported native stream parameter {stream}")
    function.__signature__ = signature.replace(
        parameters=[
            p.replace(annotation=cuda.CUstream)
            if p is stream
            else p.replace(annotation=cutlass.Float32)
            if p.annotation is RealLike
            else p.replace(annotation=cutlass.Int32)
            if p.annotation is IndexLike
            else p
            for p in signature.parameters.values()
        ]
    )
    try:
        yield
    finally:
        del function.__signature__


class NativeCompiler(AotCompiler):
    """Support EnJade's mixed scalar, pointer, strided tensor and constexpr C ABI."""

    def __init__(self, parameters: list[dict[str, str]]) -> None:
        super().__init__()
        self.parameters = parameters

    def build_fake_args(self, aot_spec: AotSpec, *, use_tvm_ffi: bool | None = None):
        import cutlass
        from cutlass import cute

        tensors, stream = super().build_fake_args(aot_spec, use_tvm_ffi=use_tvm_ffi)
        # CuTe splits 64-bit accesses if it infers the default float pointer's
        # 4-byte alignment. Preserve the declared alignment for each raw pointer.
        inputs = iter(
            native_pointer(
                cutlass.Uint8,
                0,
                cute.AddressSpace.gmem,
                assumed_align=spec.assumed_align,
            )
            if spec.dtype == "pointer" and spec.enabled
            else tensor
            for spec, tensor in zip(aot_spec.tensors, tensors, strict=True)
        )
        scalars = {
            "int | cutlass.Int32": cutlass.Int32,
            "float | cutlass.Float32": cutlass.Float32,
            "float | cutlass.Float64": cutlass.Float64,
            "int | cutlass.Uint64": cutlass.Uint64,
            "int | cutlass.Uint32": cutlass.Uint32,
            "int | cutlass.Int64": cutlass.Int64,
            "bool | cutlass.Boolean": cutlass.Boolean,
        }
        values = [
            next(inputs)
            if p["type"].removesuffix(" | None") in ("cute.Tensor", "cute.Pointer")
            else scalars[p["type"]](0)
            for p in self.parameters[:-1]
        ]
        return values, stream


@dataclass(frozen=True)
class NativeExport:
    """One owner for the symbol, ABI, specialization and native compilation."""

    name: str
    choices: tuple[bool | int | str, ...]
    symbol: str
    owner: CuteKernel[KernelSpec]
    signature: AotSpec
    axes: tuple[str, ...] = ()

    def abi(self) -> tuple[dict[str, inspect.Parameter], list[dict[str, str]]]:
        import cutlass
        from cutlass import cute
        from kCuteDSL.types import CuteStreamLike, CuteTensorLike, IndexLike

        kinds = {
            cute.Pointer: "cute.Pointer",
            CuteTensorLike: "cute.Tensor",
            Addressable: "cute.Tensor",
            IndexLike: "int | cutlass.Int32",
            cutlass.Int32: "int | cutlass.Int32",
            cutlass.Int64: "int | cutlass.Int64",
            cutlass.Boolean: "bool | cutlass.Boolean",
            RealLike: "float | cutlass.Float32",
            cutlass.Float32: "float | cutlass.Float32",
            cutlass.Float64: "float | cutlass.Float64",
            cutlass.Uint32: "int | cutlass.Uint32",
            cutlass.Uint64: "int | cutlass.Uint64",
            CuteStreamLike: "cuda.CUstream",
        }
        signature = inspect.signature(self.owner.launch, eval_str=True)
        args: list[dict[str, str]] = []
        tensors: list[tuple[str, str, bool]] = []
        for name, parameter in signature.parameters.items():
            annotation = parameter.annotation
            members = get_args(annotation)
            optional = type(None) in members
            if optional:
                (annotation,) = (t for t in members if t is not type(None))
            kind = kinds[annotation]
            if kind in ("cute.Tensor", "cute.Pointer"):
                tensors.append((name, kind, optional))
            elif optional:
                raise TypeError(f"Optional scalar {name} in {self.symbol}")
            args.append({"name": name, "type": kind + (" | None" if optional else "")})
        expected = [
            (
                t.name,
                "cute.Pointer" if t.dtype == "pointer" else "cute.Tensor",
                t.optional,
            )
            for t in self.signature.tensors
        ]
        if tensors != expected or args[-1]["type"] != "cuda.CUstream":
            raise TypeError(f"{self.symbol} launch differs from its declared ABI")
        return {
            name: inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in self.axes
        }, args

    def compile(
        self, directory: Path, architecture: str, grid_sync: Path | None
    ) -> None:
        abi = self.signature
        abi = replace(
            abi,
            name=self.symbol,
            target_arch=architecture,
            extra_options=(
                *abi.extra_options,
                *(
                    ("--link-libraries", str(grid_sync.resolve(strict=True)))
                    if grid_sync is not None
                    else ()
                ),
                "--gpu-arch",
                architecture,
                "--opt-level",
                "2",
            ),
        )
        parameters = self.abi()[1]
        if not self.symbol.isidentifier():
            raise ValueError(f"Invalid native symbol {self.symbol}")

        # Keep the registered kernel's stream ABI, config and variant spec intact.
        # Only the export name and compiler options belong to the target.
        def target_signature(kernel: CuteKernel[KernelSpec]) -> AotSpec:
            return abi

        target_type: type[CuteKernel[KernelSpec]] = type(
            f"{self.symbol}ExportKernel",
            (type(self.owner),),
            {"aot_signature": target_signature},
        )
        target = target_type(self.owner.spec)
        with native_launch_abi(target.launch):
            artifact = NativeCompiler(parameters).compile(target)
            header, obj, _ = artifact.export_c(directory, function_prefix=self.symbol)
        for output in (header, obj):
            output.replace(directory / (self.symbol + output.suffix))


def operator_exports(module: ModuleType):
    from kCuteDSL.aot import AOT_REGISTRY, resolve_kernel_variants

    owners: set[str] = set()
    for base_symbol, cls in AOT_REGISTRY.items():
        if cls.__module__ != module.__name__:
            continue
        variants = [
            (symbol, spec, cls(spec))
            for symbol, spec in resolve_kernel_variants(cls, base_symbol=base_symbol)
        ]
        entries = [
            (symbol, spec, op, op.aot_signature()) for symbol, spec, op in variants
        ]
        names = {abi.name for _, _, _, abi in entries}
        if owners & names or len(names) not in (1, len(entries)):
            raise ValueError(
                f"Inconsistent operator family in {module.__name__}: {names}"
            )
        owners.update(names)
        family = len(names) == 1 and bool(getattr(cls, "__kcutedsl_variants__", ()))
        for symbol, spec, op, abi in entries:
            if abi.enable_tvm_ffi:
                raise ValueError(f"{symbol} requires an explicit native tensor ABI")
            axes = tuple(field.name for field in fields(spec)) if family else ()
            choices = astuple(spec) if family else ()
            if any(type(v) not in (int, bool, str) for v in choices):
                raise TypeError(f"Unsupported dispatch field in {symbol}")
            export = NativeExport(abi.name, choices, symbol, op, abi, axes)
            export.abi()
            yield export


def native_exports(module_name: str) -> tuple[NativeExport, ...]:
    """Read the owning module's explicit native symbol inventory."""
    module = import_module("enjade." + module_name)
    entries = tuple(operator_exports(module))
    if not entries or len({(e.name, e.choices) for e in entries}) != len(entries):
        raise ValueError(f"Missing or duplicate operator in {module_name}")
    return entries


def _modules() -> list[str]:
    """Require a bijection between operator packages and registered AOT classes."""
    from kCuteDSL.aot import AOT_REGISTRY

    root = Path(__file__).resolve().parents[2]
    project = root.parent.parent
    packages = {
        (project / name).resolve()
        for name in KCuteConfig.load(project).enforced_modules
    }
    if not packages or any(
        not path.is_dir() or not path.is_relative_to(root) for path in packages
    ):
        raise ValueError("Missing or invalid kCuteDSL operator packages")
    kernels = {path for path in root.rglob("kernel.py")}
    unsealed = {path.parent for path in kernels} - packages
    if unsealed:
        raise ValueError(f"Unregistered kernel packages: {sorted(unsealed)}")
    modules = sorted(
        ".".join(path.relative_to(root).with_suffix("").parts) for path in kernels
    )
    owners = [import_module("enjade." + name) for name in modules]
    registered = set(AOT_REGISTRY.values())
    for owner in owners:
        declared: set[type] = {
            cls
            for cls in vars(owner).values()
            if isinstance(cls, type)
            and cls.__module__ == owner.__name__
            and issubclass(cls, CuteKernel)
        }
        active = {cls for cls in registered if cls.__module__ == owner.__name__}
        if not declared or declared != active:
            raise ValueError(
                f"Missing or shadowed AOT registration in {owner.__name__}: {declared ^ active}"
            )
    return modules


def _inventory(modules: Sequence[str], directory: Path | None = None) -> Inventory:
    """Use the same exported symbols and ABI for source types and linked kernels."""
    operations: dict[str, Operation] = {}
    kernels: dict[str, Export] = {}
    for module_name in sorted(set(modules)):
        symbols: set[str] = set()
        library = None
        metadata: tuple[int, str] | None = None
        if directory is not None:
            library = directory / (module_name.replace(".", "_") + ".so")
            contents = library.read_bytes()
            metadata = len(contents), hashlib.sha256(contents).hexdigest()
            exported = subprocess.check_output(
                ["nm", "-D", "--defined-only", library], text=True
            )
            symbols = {
                line.split()[-1] for line in exported.splitlines() if line.strip()
            }
        for entry in native_exports(module_name):
            choices, symbol = entry.choices, entry.symbol
            params, parameters = entry.abi()
            if library is not None and symbol + "_function_name" not in symbols:
                raise RuntimeError(f"{library.name} lacks compiled export {symbol}")
            operation = module_name + "." + entry.name
            if operation not in operations:
                defaults = {
                    name: p.default
                    for name, p in params.items()
                    if p.default is not inspect.Parameter.empty
                }
                operations[operation] = {
                    "parameters": list(params),
                    "defaults": defaults,
                    "variants": [],
                }
            operations[operation]["variants"].append(choices)
            if symbol in kernels:
                raise ValueError(
                    f"Native symbol exported by multiple modules: {symbol}"
                )
            exported_kernel: Export = {
                "entry": symbol,
                "operation": operation,
                "choices": choices,
                "arguments": [p["name"] for p in parameters],
                "runtime_arguments": len(parameters),
                "runtime_parameters": parameters,
            }
            if library is not None:
                assert metadata is not None
                length, digest = metadata
                exported_kernel["file"] = library.name
                exported_kernel["bytes"] = length
                exported_kernel["sha256"] = digest
            kernels[symbol] = exported_kernel
    return {"operations": operations, "kernels": kernels}


def write_manifest(directory: Path, architecture: str, modules: Sequence[str]):
    from enjade.backend.aot.bindings import write
    from enjade.backend.aot.install import ARTIFACT_ABI

    required = _modules()
    if sorted(modules) != required:
        raise ValueError("Linked module set differs from the AOT inventory")
    manifest: Manifest = {
        "abi_version": ARTIFACT_ABI,
        "architecture": architecture,
        "modules": sorted(set(modules)),
        "required_modules": required,
        **_inventory(modules, directory),
    }
    write(manifest, directory)
    write_changed(directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")


def write_declarations(directory: Path, modules: Sequence[str] | None = None):
    """Refresh editor types without compiling or loading AOT."""
    from enjade.backend.aot.bindings import stub

    declaration = stub(_inventory(_modules() if modules is None else modules))
    target = directory / "enjade" / "backend" / "aot" / "_program_types.pyi"
    # Configure also runs for host-only edits. Preserve an identical compiled
    # declaration and its binding digest when Ninja has no AOT work to do.
    if target.is_file():
        header, _, body = target.read_text().partition("\n")
        if header.startswith("# bindings-sha256: ") and body == declaration:
            return
    write_changed(
        target,
        "# Source declarations only; not proof of a compiled AOT build.\n"
        + declaration,
    )


def main() -> None:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--module")
    parser.add_argument("--modules", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--manifest", action="store_true")
    mode.add_argument("--declarations", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--depfile", type=Path)
    parser.add_argument(
        "--shard", nargs=2, metavar=("INDEX", "COUNT"), type=int, default=(0, 1)
    )
    parser.add_argument("--architecture")
    parser.add_argument("--grid-sync", type=Path)
    args = parser.parse_args()
    if args.inventory:
        if args.modules:
            parser.error("--inventory discovers the complete build automatically")
        if not args.module:
            modules = _modules()
            if args.output is not None:
                write_declarations(args.output, modules)
            print(
                json.dumps(
                    {
                        name: [entry.symbol for entry in native_exports(name)]
                        for name in modules
                    }
                )
            )
        else:
            for entry in native_exports(args.module):
                print(entry.symbol)
        return
    if args.output is None:
        parser.error("--output is required for compilation or manifest generation")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.declarations:
        write_declarations(args.output, args.modules)
        return
    if not args.architecture:
        parser.error(
            "--architecture is required for compilation and manifest generation"
        )
    if args.manifest:
        if not args.modules:
            parser.error("--manifest requires --modules")
        write_manifest(args.output, args.architecture, args.modules)
        return
    if not args.module:
        parser.error("compilation requires --module")
    # Reject duplicate or stale inventories before any expensive compilation.
    # Compile the module's declared tuples, never a product of per-axis values.
    entries = native_exports(args.module)
    index, count = args.shard
    if not 0 <= index < count <= len(entries):
        parser.error("invalid native variant shard")
    for entry in entries[index::count]:
        entry.compile(args.output, args.architecture, args.grid_sync)
    if args.depfile is not None:
        root = Path(__file__).resolve().parents[2]
        dependencies = sorted(
            {
                str(Path(filename).resolve())
                for module in tuple(sys.modules.values())
                if (filename := getattr(module, "__file__", None))
                and Path(filename).resolve().is_relative_to(root)
            }
        )

        def escape(path: str | Path):
            return str(path).replace("$", "$$").replace("#", "\\#").replace(" ", "\\ ")

        # The owning module remains stable when specializations are added/removed.
        # Listing the old per-variant outputs makes Ninja reject the next inventory.
        args.depfile.write_text(
            escape(args.output / f"codegen-{index}.stamp")
            + ": "
            + " ".join(map(escape, dependencies))
            + "\n"
        )


if __name__ == "__main__":
    main()
