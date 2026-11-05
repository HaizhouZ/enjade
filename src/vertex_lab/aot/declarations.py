"""Build-only discovery of bounded variants declared on device factories."""

import ast
import hashlib
import linecache
import textwrap
import types
import importlib
import inspect
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

from tilelang.language.eager.builder import JITFunc


def dispatch_key(operation, choices):
    return operation + ":" + json.dumps(choices, separators=(",", ":"))


def variants(
    *choices, policy="jit", state=None, bind=False, selected=False, group=True
):
    def declare(factory):
        if isinstance(factory, JITFunc):
            factory.set_mode("eager")
            factory.__module__ = factory.orig_func.__module__
        factory.aot_choices = choices
        factory.aot_policy = policy
        factory.aot_state = state
        factory.aot_runtime_binding = bind
        factory.aot_runtime_selected = selected
        factory.aot_runtime_group = group
        return factory

    return declare


def native_fields(owner, _seen=None):
    """Native storage declared on an owner, including its member objects."""
    from tvm.tirx import Buffer, Var

    if _seen is None:
        _seen = set()
    if id(owner) in _seen:
        return {}
    if not inspect.isclass(owner):
        try:
            instance_members = vars(owner)
        except TypeError:
            return {}
    _seen.add(id(owner))
    kind = owner if inspect.isclass(owner) else type(owner)
    members = {}
    for base in reversed(kind.__mro__):
        members.update(vars(base))
    if not inspect.isclass(owner):
        members.update(instance_members)
    fields = {}
    for name, value in members.items():
        if name.startswith("_"):
            continue
        if isinstance(value, (Buffer, Var)):
            fields[name] = value
        elif isinstance(value, (tuple, list)):
            for index, operand in enumerate(value):
                if isinstance(operand, (Buffer, Var)):
                    fields[f"{name}[{index}]"] = operand
                elif operand is not None and not inspect.isclass(operand):
                    for member, child in native_fields(operand, _seen).items():
                        fields[f"{name}[{index}].{member}"] = child
        elif (
            value is not None
            and not inspect.isroutine(value)
            and not inspect.isclass(value)
        ):
            for member, operand in native_fields(value, _seen).items():
                fields[name + "." + member] = operand
    _seen.remove(id(owner))
    return fields


def _tilelang_method(method):
    """Give TileLang an inspectable compile-time copy with a non-conflicting receiver."""
    source = textwrap.dedent(inspect.getsource(method))
    tree = ast.parse(source)
    function = next(
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    parameters = (*function.args.posonlyargs, *function.args.args)
    if not parameters or parameters[0].arg != "self":
        return method
    function.decorator_list = []
    if any(
        isinstance(node, ast.Name) and node.id == "this"
        or isinstance(node, ast.arg) and node.arg == "this"
        for node in ast.walk(function)
    ):
        raise ValueError(f"{method.__qualname__}: receiver rename conflicts with this")

    class RenameReceiver(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id == "self":
                node.id = "this"
            return node

        def visit_arg(self, node):
            if node.arg == "self":
                node.arg = "this"
            return self.generic_visit(node)

        def visit_Nonlocal(self, node):
            node.names = ["this" if name == "self" else name for name in node.names]
            return node

    function = RenameReceiver().visit(function)
    ast.fix_missing_locations(function)
    freevars = method.__code__.co_freevars
    if "self" in freevars or any(
        isinstance(node, ast.Global) and "self" in node.names
        for node in ast.walk(function)
    ):
        raise ValueError(f"{method.__qualname__}: unsupported receiver scope")
    source = "def _vertex_aot_enclosure(" + ", ".join(freevars) + "):\n"
    source += textwrap.indent(ast.unparse(function), "    ") + "\n"
    path = inspect.getsourcefile(method) or inspect.getfile(method)
    digest = hashlib.sha256((method.__qualname__ + source).encode()).hexdigest()[:16]
    filename = str(Path(path).resolve()) + ".aot-" + digest + ".py"
    linecache.cache[filename] = (
        len(source), None, source.splitlines(keepends=True), filename
    )
    module = compile(source, filename, "exec", dont_inherit=True)
    enclosure = next(
        value for value in module.co_consts if isinstance(value, types.CodeType)
    )
    code = next(
        value for value in enclosure.co_consts
        if isinstance(value, types.CodeType) and value.co_name == method.__name__
    )
    if code.co_freevars != freevars:
        raise ValueError(f"{method.__qualname__}: closure changed during receiver conversion")
    result = types.FunctionType(
        code, method.__globals__, method.__name__,
        method.__defaults__, method.__closure__,
    )
    result.__kwdefaults__ = method.__kwdefaults__
    result.__annotations__ = method.__annotations__
    result.__module__ = method.__module__
    result.__qualname__ = method.__qualname__
    return result


def export_methods(*owners):
    """Export declared class methods against their native symbolic fields."""
    import tilelang.language as T

    exports = {}
    for owner in owners:
        methods = vars(owner)
        has_direct = False
        for method in methods.values():
            if inspect.isfunction(method):
                try:
                    method.aot_choices
                except AttributeError:
                    continue
                has_direct = True
                break
        if not has_direct:
            methods = {}
            for base in reversed(owner.__mro__):
                methods.update(vars(base))
        for name, method in methods.items():
            if inspect.isfunction(method):
                try:
                    choices_list = method.aot_choices
                except AttributeError:
                    continue
                factory = variants(*choices_list, policy=method.aot_policy)(
                    T.prim_func(_tilelang_method(method), eager_jit=True)
                )
                factory.aot_original = method
                if method.aot_runtime_binding:
                    factory.aot_runtime_binding = {
                        "owner": owner.__name__,
                        "selected": method.aot_runtime_selected,
                        "group": method.aot_runtime_group,
                    }
                    if isinstance(method.aot_runtime_binding, Enum):
                        factory.aot_runtime_binding["condition"] = (
                            method.aot_runtime_binding.name
                        )
                signature = compile_signature(factory)
                states = {}
                for choice in choices_list:
                    arguments = signature.bind(*choice)
                    arguments.apply_defaults()
                    try:
                        variant_state = owner._aot_variant_state
                    except AttributeError:
                        variant_state = False
                    state = (
                        owner(None, **arguments.arguments) if variant_state else owner()
                    )
                    if callable(method.aot_state):
                        method.aot_state(state, *choice)
                    else:
                        try:
                            configure = owner._configure
                        except AttributeError:
                            pass
                        else:
                            configure(state, *choice)
                    normalized = tuple(arguments.arguments.values())
                    states[normalized] = state
                factory.aot_state = states
                exports[name + "_program"] = factory
    return exports


def compile_signature(factory):
    signature = inspect.signature(factory)
    if isinstance(factory, JITFunc):
        signature = signature.replace(
            parameters=[
                parameter
                for name, parameter in signature.parameters.items()
                if name not in factory.tensor_args and name not in ("self", "this")
            ]
        )
    return signature


@dataclass(frozen=True)
class Entry:
    choices: tuple
    policy: str
    operation: str
    factory: Callable

    def lower(self):
        from tvm.tirx import Buffer, PrimFunc, Var
        from tvm.script.ir_builder import IRBuilder

        factory = self.factory
        state = factory.aot_state
        if isinstance(state, dict):
            state = state[self.choices]
        if state is not None:
            operands = native_fields(state)
            unique = {}
            seen = set()
            for name, operand in operands.items():
                if id(operand) not in seen:
                    unique[name] = operand
                    seen.add(id(operand))
            operands = unique
            for name, operand in operands.items():
                IRBuilder.name(
                    name.replace(".", "_").replace("[", "_").replace("]", ""), operand
                )
        function = (
            factory(state, *self.choices)
            if factory.aot_state is not None
            else factory(*self.choices)
        )
        if factory.aot_state is None:
            return function, None
        try:
            prune_unused = state._aot_prune_unused
        except AttributeError:
            prune_unused = False
        if prune_unused:
            from tvm.tirx import analysis

            used = set(analysis.undefined_vars(function.body))
            selected = {
                name: operand
                for name, operand in operands.items()
                if (operand.data if isinstance(operand, Buffer) else operand) in used
            }
            supplied = {
                operand for operand in selected.values() if isinstance(operand, Var)
            }
            for operand in selected.values():
                if isinstance(operand, Buffer):
                    for dimension in operand.shape:
                        supplied.update(analysis.undefined_vars(dimension))
            missing = used - supplied
            for name, operand in sorted(
                operands.items(),
                key=lambda item: (
                    len(item[1].shape) if isinstance(item[1], Buffer) else 0
                ),
            ):
                if name in selected or not isinstance(operand, Buffer):
                    continue
                dimensions = set()
                for dimension in operand.shape:
                    dimensions.update(analysis.undefined_vars(dimension))
                if dimensions & missing:
                    selected[name] = operand
                    missing.difference_update(dimensions)
            operands = {
                name: operand for name, operand in operands.items() if name in selected
            }
            # Macro-local aliases must not rename the public native ABI fields.
        for name, operand in operands.items():
            IRBuilder.name(
                name.replace(".", "_").replace("[", "_").replace("]", ""), operand
            )
        parameters, buffers = [], {}
        for operand in operands.values():
            if isinstance(operand, Buffer):
                parameter = Var(operand.name + "_handle", "handle")
                buffers[parameter] = operand
            else:
                parameter = operand
            parameters.append(parameter)
        parameters.extend(function.params)
        buffers.update(function.buffer_map)
        return PrimFunc(
            parameters, function.body, buffer_map=buffers, attrs=function.attrs
        ), operands

    @property
    def name(self):
        digest = hashlib.sha256(
            dispatch_key(self.operation, self.choices).encode()
        ).hexdigest()[:12]
        return self.operation.replace(".", "_") + "_" + digest

    @property
    def signature(self):
        parameters = compile_signature(self.factory).parameters
        signature = {
            "parameters": list(parameters),
            "defaults": {
                name: p.default
                for name, p in parameters.items()
                if p.default is not inspect.Parameter.empty
            },
        }
        if self.factory.aot_runtime_binding:
            signature["runtime_binding"] = self.factory.aot_runtime_binding
        return signature


def entries():
    """Discover decorated modules; no second list of modules or operations."""
    root = Path(__file__).resolve().parents[1]
    result = []
    modules = []
    for path in sorted(root.rglob("*.py")):
        if not any(
            marker in path.read_text() for marker in ("variants(", "export_methods(")
        ):
            continue
        module_name = ".".join(path.relative_to(root).with_suffix("").parts)
        modules.append(
            (module_name, importlib.import_module("vertex_lab." + module_name))
        )
    exported = set()
    for _, module in modules:
        for factory in vars(module).values():
            if isinstance(factory, JITFunc) and factory.aot_state is not None:
                try:
                    original = factory.aot_original
                except AttributeError:
                    original = factory.orig_func
                exported.add(original)
    for _, module in modules:
        for owner in tuple(vars(module).values()):
            if not inspect.isclass(owner) or owner.__module__ != module.__name__:
                continue
            pending = {
                name: method
                for name, method in vars(owner).items()
                if inspect.isfunction(method)
                and "aot_choices" in vars(method)
                and method not in exported
                and name + "_program" not in vars(module)
            }
            if pending:
                generated = export_methods(owner)
                for name, method in pending.items():
                    vars(module)[name + "_program"] = generated[name + "_program"]
                    exported.add(method)
    for module_name, module in modules:
        for name, factory in vars(module).items():
            try:
                choices_list = factory.aot_choices
                state = factory.aot_state
            except AttributeError:
                continue
            if factory.__module__ != module.__name__ and state is None:
                continue
            signature = compile_signature(factory)
            seen = set()
            for choices in choices_list:
                bound = signature.bind(*choices)
                bound.apply_defaults()
                choices = tuple(bound.arguments.values())
                if choices in seen:
                    raise ValueError(
                        f"Duplicate variant: {module_name}.{name} {choices}"
                    )
                seen.add(choices)
                result.append(
                    Entry(
                        choices, factory.aot_policy, module_name + "." + name, factory
                    )
                )
    return result
