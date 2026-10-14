"""Build-only discovery of bounded variants declared on device factories."""

from dataclasses import dataclass
import hashlib
import importlib
import inspect
from pathlib import Path

from vertex_lab.aot.dispatch import dispatch_key


def variants(*choices, policy="jit"):
    def declare(factory):
        factory.aot_choices = choices
        factory.aot_policy = policy
        return factory

    return declare


@dataclass(frozen=True)
class Entry:
    factory: object
    choices: tuple
    policy: str
    operation: str

    @property
    def name(self):
        digest = hashlib.sha256(
            dispatch_key(self.operation, self.choices).encode()
        ).hexdigest()[:12]
        return self.operation.replace(".", "_") + "_" + digest

    @property
    def signature(self):
        parameters = inspect.signature(self.factory).parameters
        return {
            "parameters": list(parameters),
            "defaults": {
                name: p.default
                for name, p in parameters.items()
                if p.default is not inspect.Parameter.empty
            },
        }


def entries():
    """Discover decorated modules; no second list of modules or operations."""
    root = Path(__file__).resolve().parents[1]
    result = []
    for path in sorted(root.rglob("*.py")):
        if "@variants(" not in path.read_text():
            continue
        module_name = ".".join(path.relative_to(root).with_suffix("").parts)
        module = importlib.import_module("vertex_lab." + module_name)
        for name, factory in vars(module).items():
            if (
                not hasattr(factory, "aot_choices")
                or factory.__module__ != module.__name__
            ):
                continue
            signature = inspect.signature(factory)
            seen = set()
            for choices in factory.aot_choices:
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
                        factory, choices, factory.aot_policy, module_name + "." + name
                    )
                )
    return result
