"""Build typed native exports from the existing compiler manifest.

Only this load boundary refers to external operation labels. Simulation code
uses the generated dataclasses and named members, never operation strings.
"""

import hashlib
from collections import defaultdict
from pathlib import Path


def module_path(operation):
    parts = operation.split(".")
    return tuple(
        part.removesuffix("_kernels")
        if i < len(parts) - 1
        else part
        for i, part in enumerate(parts)
    )


def generate(manifest, *, type_stub=False):
    tree = {}
    call_types, protocols = {}, []
    protocol_types = {}
    for entry in manifest["kernels"].values():
        if "runtime_parameters" in entry:
            key = (entry["operation"], tuple((p["name"], p["type"]) for p in entry["runtime_parameters"]))
            if key in protocol_types:
                call_types[(entry["operation"], tuple(entry["choices"]))] = protocol_types[key]
                continue
            call_type = entry["entry"].title().replace("_", "") + "Kernel"
            parameters = ", ".join(
                parameter["name"] + ": " + parameter["type"]
                for parameter in entry["runtime_parameters"]
            )
            arguments = ", " + parameters if parameters else ""
            protocols.append(
                f"class {call_type}(Protocol):\n"
                f"    def __call__(self{arguments}, /) -> None: ..."
            )
            protocol_types[key] = call_type
            call_types[(entry["operation"], tuple(entry["choices"]))] = call_type
    for operation, signature in manifest["operations"].items():
        categorical = [
            i
            for i in range(len(signature["parameters"]))
            if all(isinstance(row[i], str) for row in signature["variants"])
        ]
        groups = defaultdict(list)
        for choices in signature["variants"]:
            groups[tuple(choices[i] for i in categorical)].append(choices)
        for labels, variants in groups.items():
            path = (*module_path(operation), *labels)
            node = tree
            for name in path[:-1]:
                node = node.setdefault(name, {})
            node[path[-1]] = (operation, signature, categorical, variants)

    classes = []
    entries = list(manifest["kernels"].values())
    indices = {
        (entry["operation"], tuple(entry["choices"])): index
        for index, entry in enumerate(entries)
    }

    def emit(node, path=()):
        classname = "".join(part.title().replace("_", "") for part in path) + "Programs"
        fields, methods, initializers = [], [], []
        for name, value in node.items():
            if isinstance(value, dict):
                child, initialization = emit(value, (*path, name))
                fields.append(f"    {name}: {child}")
                initializers.append(f"{name}={initialization}")
                continue
            operation, signature, categorical, variants = value
            variant_types = [call_types.get((operation, tuple(choice)), "NativeKernel") for choice in variants]
            call_type = " | ".join(dict.fromkeys(variant_types))
            remaining = [
                i for i in range(len(signature["parameters"])) if i not in categorical
            ]
            parameters = []
            for i in remaining:
                parameter = signature["parameters"][i]
                types = {type(row[i]).__name__ for row in variants}
                annotation = " | ".join(sorted(types))
                defaults = signature["defaults"]
                suffix = f" = {defaults[parameter]!r}" if parameter in defaults else ""
                parameters.append(f"{parameter}: {annotation}{suffix}")
            conditions = [
                " and ".join(
                    f"{signature['parameters'][i]} is {choices[i]!r}"
                    if isinstance(choices[i], bool)
                    else f"{signature['parameters'][i]} == {choices[i]!r}"
                    for i in remaining
                )
                for choices in variants
            ]
            if not remaining:
                fields.append(f"    {name}: {call_type}")
                initializers.append(
                    f"{name}=library.kernels[{indices[(operation, tuple(variants[0]))]}]"
                )
                continue
            if type_stub and len(set(variant_types)) > 1:
                for choice, variant_type in zip(variants, variant_types, strict=True):
                    selected_parameters = ", ".join(
                        f"{signature['parameters'][i]}: Literal[{choice[i]!r}]"
                        for i in remaining
                    )
                    methods.extend(("    @overload",
                                    f"    def {name}(self, {selected_parameters}) -> {variant_type}:"))
                methods.append("    @overload")
            methods.append(
                f"    def {name}(self, {', '.join(parameters)}) -> {call_type}:"
            )
            for index, (choices, condition) in enumerate(
                zip(variants, conditions, strict=True)
            ):
                field = f"_{name}_{index}"
                fields.append(f"    {field}: {variant_types[index]}")
                initializers.append(
                    f"{field}=library.kernels[{indices[(operation, tuple(choices))]}]"
                )
                methods.extend(
                    (f"        if {condition}:", f"            return self.{field}")
                )
            methods.append(
                f"        raise ValueError('Unsupported native configuration for {'.'.join((*path, name))}')"
            )
            methods.append("")
        if type_stub:
            fields = [field for field in fields if not field.lstrip().startswith("_")]
            methods = [line + " ..." if line.startswith("    def ") else line
                       for line in methods if line.startswith(("    def ", "    @overload"))]
        classes.append(
            "\n".join(
                (
                    "@dataclass(frozen=True, slots=True)",
                    f"class {classname}:",
                    *fields,
                    "",
                    *methods,
                )
            )
        )
        return classname, f"{classname}({', '.join(initializers)})"

    _, initialization = emit(tree)
    return "\n\n".join(
        (
            '"""Generated native exports; regenerate through the AOT build."""',
            "from dataclasses import dataclass\nfrom vertex_lab.aot.library import Library, NativeKernel"
            + ("\nfrom typing import Literal, Protocol, overload\nimport cutlass\nfrom cutlass import cute\nimport cuda.bindings.driver as cuda" if protocols else ""),
            *protocols,
            *classes,
            "def bind(library: Library) -> Programs:\n"
            + ("    ...\n" if type_stub else f"    return {initialization}\n"),
        )
    )


def stub(manifest):
    """Emit type declarations from export metadata, without parsing source."""
    return generate(manifest, type_stub=True)


def write(manifest, directory, *, update_stub=True):
    source = generate(manifest)
    if update_stub:
        type_directory = Path(directory).parent / "types" / "vertex_lab" / "aot"
        type_directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(source.encode()).hexdigest()
        type_path = type_directory / "_program_types.pyi"
        declarations = f"# bindings-sha256: {digest}\n" + stub(manifest)
        if not type_path.is_file() or type_path.read_text() != declarations:
            type_path.write_text(declarations)
    target = Path(directory) / "programs.py"
    if not target.is_file() or target.read_text() != source:
        target.write_text(source)
    manifest["bindings"] = dict(
        file=target.name,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        bytes=target.stat().st_size,
    )
