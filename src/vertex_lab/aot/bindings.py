"""Build typed native exports from the existing compiler manifest.

Only this load boundary refers to external operation labels. Simulation code
uses the generated dataclasses and named members, never operation strings.
"""

import ast
import hashlib
from collections import defaultdict
from pathlib import Path


def module_path(operation):
    parts = operation.split(".")
    return tuple(
        part.removesuffix("_kernels")
        if i < len(parts) - 1
        else part.removesuffix("_program")
        for i, part in enumerate(parts)
    )


def generate(manifest):
    tree = {}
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
    field_binders, binder_names = [], {}
    entries = list(manifest["kernels"].values())
    indices = {
        (entry["operation"], tuple(entry["choices"])): index
        for index, entry in enumerate(entries)
    }

    def field_binder(operation, choices):
        entry = entries[indices[(operation, tuple(choices))]]
        arguments = entry["arguments"]
        runtime_arguments = entry["runtime_arguments"]
        fields = tuple(
            arguments[:-runtime_arguments] if runtime_arguments else arguments
        )
        if fields not in binder_names:
            name = f"_bind_fields_{len(binder_names)}"
            binder_names[fields] = name
            operands = ", ".join(f"owner.{field}" for field in fields)
            field_binders.append(
                f"def {name}(function, owner):\n    return partial(function, {operands})"
            )
        return binder_names[fields]

    def emit(node, path=()):
        classname = "".join(part.title().replace("_", "") for part in path) + "Programs"
        fields, methods, initializers = [], [], []
        owner_binders = defaultdict(list)
        owner_parameters = defaultdict(dict)
        for name, value in node.items():
            if isinstance(value, dict):
                child, initialization = emit(value, (*path, name))
                fields.append(f"    {name}: {child}")
                initializers.append(f"{name}={initialization}")
                continue
            operation, signature, categorical, variants = value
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
            try:
                binding = signature["runtime_binding"]
            except KeyError:
                binding = None
            if binding:
                binder_parameters = "".join(
                    f", {parameter}" for parameter in parameters
                )
                methods.append(
                    f"    def bind_kernel_{name}(self, owner{binder_parameters}):"
                )
                if not remaining:
                    binder = field_binder(operation, variants[0])
                    methods.append(f"        return {binder}(self.{name}, owner)")
                else:
                    for index, (choices, condition) in enumerate(
                        zip(variants, conditions, strict=True)
                    ):
                        binder = field_binder(operation, choices)
                        methods.extend(
                            (
                                f"        if {condition}:",
                                f"            return {binder}(self._{name}_{index}, owner)",
                            )
                        )
                    methods.append(
                        f"        raise ValueError('Unsupported native configuration for {'.'.join((*path, name))}')"
                    )
                methods.append("")
                selected = binding["selected"] if "selected" in binding else False
                grouped = binding["group"] if "group" in binding else True
                for choices in (
                    (variants[:1] if selected else variants) if grouped else ()
                ):
                    suffix = (
                        "_" + "_".join(str(choices[i]).lower() for i in remaining)
                        if len(variants) > 1 and not selected
                        else ""
                    )
                    field = f"call_{name}{suffix}"
                    if not field.isidentifier():
                        raise ValueError(f"Invalid generated kernel member: {field}")
                    arguments = []
                    for i in remaining:
                        values = {row[i] for row in variants}
                        if selected and len(values) > 1:
                            parameter = signature["parameters"][i]
                            types = " | ".join(
                                sorted({type(value).__name__ for value in values})
                            )
                            owner_parameters[binding["owner"]][parameter] = types
                            arguments.append(parameter)
                        else:
                            arguments.append(repr(choices[i]))
                    arguments = ", ".join(arguments)
                    arguments = f", {arguments}" if arguments else ""
                    call = f"self.bind_kernel_{name}(owner{arguments})"
                    if "condition" in binding:
                        condition = binding["condition"]
                        owner_binders[binding["owner"]].append(
                            f"        if owner.{condition}:\n            owner.{field} = {call}"
                        )
                    else:
                        owner_binders[binding["owner"]].append(
                            f"        owner.{field} = {call}"
                        )
            if not remaining:
                fields.append(f"    {name}: NativeKernel")
                initializers.append(
                    f"{name}=library.kernels[{indices[(operation, tuple(variants[0]))]}]"
                )
                continue
            methods.append(
                f"    def {name}(self, {', '.join(parameters)}) -> NativeKernel:"
            )
            for index, (choices, condition) in enumerate(
                zip(variants, conditions, strict=True)
            ):
                field = f"_{name}_{index}"
                fields.append(f"    {field}: NativeKernel")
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
        for owner, assignments in owner_binders.items():
            parameters = "".join(
                f", {name}: {kind}" for name, kind in owner_parameters[owner].items()
            )
            methods.extend(
                (
                    f"    def bind_{owner.lower()}(self, owner{parameters}):",
                    *assignments,
                    "",
                )
            )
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
            "from dataclasses import dataclass\nfrom functools import partial\nfrom vertex_lab.aot.library import Library, NativeKernel",
            *field_binders,
            *classes,
            "def bind(library: Library) -> Programs:\n"
            + f"    return {initialization}\n",
        )
    )


def stub(source):
    """Generate the public type surface from the same compiled export tree."""
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if not isinstance(node, ast.FunctionDef)]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            node.body = [
                item
                for item in node.body
                if not isinstance(item, ast.AnnAssign)
                or not item.target.id.startswith("_")
            ]
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    item.body = [ast.Expr(ast.Constant(Ellipsis))]
        elif (
            isinstance(node, ast.ImportFrom) and node.module == "vertex_lab.aot.library"
        ):
            node.names = [ast.alias("NativeKernel")]
    return ast.unparse(ast.fix_missing_locations(tree)) + "\n"


def write(manifest, directory, *, update_stub=True):
    source = generate(manifest)
    if update_stub:
        type_directory = Path(directory).parent / "types" / "vertex_lab" / "aot"
        type_directory.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(source.encode()).hexdigest()
        (type_directory / "_program_types.pyi").write_text(
            f"# bindings-sha256: {digest}\n" + stub(source)
        )
    target = Path(directory) / "programs.py"
    target.write_text(source)
    manifest["bindings"] = dict(
        file=target.name,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        bytes=target.stat().st_size,
    )
