"""CuTe native AOT export entry point, invoked only by CMake."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from importlib import import_module
from pathlib import Path
from typing import get_args


def write_changed(path, text):
    """Keep unchanged inputs' timestamps so CMake can reuse compiled outputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)


def native_exports(module_name):
    """Read the owning module's explicit native symbol inventory."""
    module = import_module("enjade." + module_name)
    exports = tuple(module.aot_exports())
    symbols = set()
    specializations = set()
    for function, choices, symbol in exports:
        if not symbol.isidentifier() or symbol in symbols:
            raise ValueError(f"Invalid or duplicate native symbol: {symbol}")
        key = (function.__name__, choices)
        if key in specializations or choices not in function.aot_choices:
            raise ValueError(f"Duplicate or undeclared specialization: {key}")
        symbols.add(symbol)
        specializations.add(key)
    declared = {
        (factory.__name__, choices)
        for factory in vars(module).values()
        if hasattr(factory, "aot_choices") and factory.__module__ == module.__name__
        for choices in factory.aot_choices
    }
    if specializations != declared:
        raise ValueError(f"Native exports do not cover declared variants in {module_name}")
    return exports


def runtime_parameters(function):
    """Describe the native Python loader call using the launch function's types."""
    import cutlass
    from cutlass import cute
    import cuda.bindings.driver as cuda
    from enjade.aot.declarations import compile_signature

    types = {cute.Pointer: "cute.Pointer", cute.Tensor: "cute.Tensor",
             cuda.CUstream: "cuda.CUstream", cutlass.Boolean: "bool | cutlass.Boolean"}
    for scalar in (cutlass.Int32, cutlass.Uint32, cutlass.Int64, cutlass.Uint64):
        types[scalar] = "int | cutlass." + scalar.__name__
    for scalar in (cutlass.Float32, cutlass.Float64):
        types[scalar] = "float | cutlass." + scalar.__name__
    static = compile_signature(function).parameters
    signature = inspect.signature(function, eval_str=True)
    parameters = []
    for name, parameter in signature.parameters.items():
        if name in static or name in ("self", "this"):
            continue
        annotation = parameter.annotation
        members = get_args(annotation)
        if type(None) in members:
            # The native Python loader retains the original Optional parameter
            # even when a specialization omits that operand from its C ABI.
            annotation, = (member for member in members if member is not type(None))
        if annotation not in types:
            raise TypeError(f"Missing native ABI type: {function.__name__}.{name}")
        parameters.append(dict(name=name, type=types[annotation] +
                               (" | None" if type(None) in members else "")))
    return parameters


def write_manifest(directory, architecture, modules):
    """Describe linked native modules; this step never invokes the compiler."""
    from enjade.aot.bindings import write
    from enjade.aot.declarations import Entry
    from enjade.aot.install import ARTIFACT_ABI

    operations, kernels = {}, {}
    for module_name in sorted(set(modules)):
        library = directory / (module_name.replace(".", "_") + ".so")
        contents = library.read_bytes()
        metadata = dict(file=library.name, bytes=len(contents),
                        sha256=hashlib.sha256(contents).hexdigest())
        for function, choices, symbol in native_exports(module_name):
            operation = module_name + "." + function.__name__
            entry = Entry(choices, function.aot_policy, operation, function)
            if operation not in operations:
                operations[operation] = dict(entry.signature, variants=[])
            operations[operation]["variants"].append(choices)
            parameters = runtime_parameters(function)
            arguments = [parameter["name"] for parameter in parameters]
            if symbol in kernels:
                raise ValueError(f"Native symbol exported by multiple modules: {symbol}")
            kernels[symbol] = dict(metadata, entry=symbol, operation=operation,
                                   choices=choices, arguments=arguments,
                                   runtime_arguments=len(arguments), runtime_parameters=parameters)
    # A partition build remains useful, but cannot masquerade as a full wheel.
    root = Path(__file__).resolve().parents[1]
    required_modules = sorted(
        ".".join(path.relative_to(root).with_suffix("").parts)
        for path in root.rglob("*.py")
        if any(line.startswith("def aot_exports(") for line in path.read_text().splitlines())
    )
    manifest = dict(abi_version=ARTIFACT_ABI, architecture=architecture,
                    modules=sorted(set(modules)), required_modules=required_modules,
                    operations=operations, kernels=kernels, runtime_libraries=[])
    write(manifest, directory)
    write_changed(directory / "manifest.json", json.dumps(manifest, indent=2) + "\n")


def write_declarations(directory, modules=None):
    """Refresh editor types from declarations without compiling or loading AOT."""
    from enjade.aot.bindings import stub
    from enjade.aot.declarations import entries

    operations, kernels = {}, {}
    for entry in entries(modules):
        operation = entry.operation
        if operation not in operations:
            operations[operation] = dict(entry.signature, variants=[])
        operations[operation]["variants"].append(entry.choices)
        metadata = dict(operation=operation, choices=entry.choices,
                        entry=entry.name, arguments=[], runtime_arguments=0)
        if hasattr(import_module(entry.factory.__module__), "aot_exports"):
            parameters = runtime_parameters(entry.factory)
            metadata.update(runtime_parameters=parameters,
                            arguments=[parameter["name"] for parameter in parameters],
                            runtime_arguments=len(parameters))
        kernels[entry.name] = metadata
    declaration = stub(dict(operations=operations, kernels=kernels))
    write_changed(directory / "enjade" / "aot" / "_program_types.pyi",
                  "# Source declarations only; not proof of a compiled AOT build.\n" + declaration)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--module")
    parser.add_argument("--modules", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--manifest", action="store_true")
    mode.add_argument("--declarations", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--depfile", type=Path)
    parser.add_argument("--architecture")
    args = parser.parse_args()
    if args.inventory:
        if bool(args.module) == bool(args.modules):
            parser.error("--inventory requires either --module or --modules")
        if args.modules:
            print(json.dumps({
                name: [symbol for _, _, symbol in native_exports(name)]
                for name in dict.fromkeys(args.modules)
            }))
        else:
            for _, _, symbol in native_exports(args.module):
                print(symbol)
        return
    if args.output is None:
        parser.error("--output is required for compilation or manifest generation")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.declarations:
        write_declarations(args.output, args.modules)
        return
    if not args.architecture:
        parser.error("--architecture is required for compilation and manifest generation")
    if args.manifest:
        if not args.modules:
            parser.error("--manifest requires --modules")
        write_manifest(args.output, args.architecture, args.modules)
        return
    if not args.module:
        parser.error("compilation requires --module")
    # Reject duplicate or stale inventories before any expensive compilation.
    # Compile the module's declared tuples, never a product of per-axis values.
    from cutlass import cute

    exports = native_exports(args.module)
    module = import_module("enjade." + args.module)
    for function, choices, symbol in exports:
        cute.compile(function, *module.aot_arguments(function, choices),
                     options=f"--gpu-arch {args.architecture} --opt-level 2").export_to_c(str(args.output), symbol)
    if args.depfile is not None:
        root = Path(__file__).resolve().parents[1]
        dependencies = sorted({
            str(Path(filename).resolve())
            for module in tuple(sys.modules.values())
            if (filename := getattr(module, "__file__", None))
            and Path(filename).resolve().is_relative_to(root)
        })
        def escape(path):
            return str(path).replace("$", "$$").replace("#", "\\#").replace(" ", "\\ ")
        # The owning module remains stable when specializations are added/removed.
        # Listing the old per-variant outputs makes Ninja reject the next inventory.
        args.depfile.write_text(escape(args.output / "codegen.stamp") + ": " +
                                " ".join(map(escape, dependencies)) + "\n")


if __name__ == "__main__":
    main()
