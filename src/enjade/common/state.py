"""Structural contracts for host bindings. No device reads or kernel dependencies."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum, auto
from functools import lru_cache
from inspect import get_annotations, signature
from typing import ClassVar, Protocol, TypeVar, runtime_checkable

Snapshot = TypeVar("Snapshot")


@runtime_checkable
class ManagedState(Protocol[Snapshot]):
    """A binding transaction must be able to round-trip the same snapshot type."""

    def save_bindings(self) -> Snapshot: ...
    def restore_bindings(self, saved: Snapshot, /) -> None: ...
    def validate_bindings(self) -> None: ...


@lru_cache(maxsize=256)
def _check_method(function, arity: int) -> None:
    signature(function).bind(*([None] * arity))


def require_state(owner: ManagedState[Snapshot]) -> None:
    # runtime_checkable only checks names. Check callable shapes before the
    # first write, including the restore method that only runs on failure.
    if not isinstance(owner, ManagedState):
        raise TypeError(f"{type(owner).__name__} does not implement ManagedState")
    for method, arity in ((owner.save_bindings, 0), (owner.restore_bindings, 1),
                          (owner.validate_bindings, 0)):
        function = getattr(method, "__func__", None)
        if function is None:
            signature(method).bind(*([None] * arity))
        else:
            _check_method(function, arity + 1)


@contextmanager
def binding_change(*owners: ManagedState[Snapshot]) -> Iterator[None]:
    """Validate before publication. Restore host references in reverse order.

    Stage new buffers privately. A snapshot cannot undo writes to live GPU memory.
    """
    for owner in owners:
        require_state(owner)
    saved = [(owner, owner.save_bindings()) for owner in owners]
    try:
        yield
        for owner in owners:
            owner.validate_bindings()
    except BaseException:
        for owner, snapshot in reversed(saved):
            owner.restore_bindings(snapshot)
        raise


Bindings = dict[str, object]


class BindingOwner(ABC):
    """Reference-only snapshot implementation for Python runtime objects."""

    def save_bindings(self) -> Bindings:
        return vars(self).copy()

    def restore_bindings(self, saved: Bindings, /) -> None:
        vars(self).clear()
        vars(self).update(saved)

    @abstractmethod
    def validate_bindings(self) -> None:
        """Check the invariants of this owner without synchronizing the device."""


class Lifetime(Enum):
    WORLD = auto()
    SOLVER = auto()
    CAPTURE = auto()


class StateRecord(BindingOwner):
    """Closed storage layout. All declared fields are required unless conditional."""

    lifetime: ClassVar[Lifetime]
    _fields: ClassVar[frozenset[str]]
    _conditional: ClassVar[frozenset[str]]

    def __init_subclass__(cls, *, lifetime: Lifetime, conditional: str = "") -> None:
        super().__init_subclass__()
        if not isinstance(lifetime, Lifetime):
            raise TypeError(f"{cls.__name__} needs a Lifetime")
        cls.lifetime = lifetime
        fields = set(get_annotations(cls))
        optional = set(conditional.split())
        for base in cls.__bases__:
            if issubclass(base, StateRecord) and base is not StateRecord:
                fields.update(base._fields)
                optional.update(base._conditional)
        if optional - fields:
            raise TypeError(f"{cls.__name__}: unknown conditional fields {sorted(optional - fields)}")
        cls._fields = frozenset(fields)
        cls._conditional = frozenset(optional)

    def validate_bindings(self) -> None:
        cls = type(self)
        extra = vars(self).keys() - cls._fields - {"__orig_class__"}
        missing = {name for name in cls._fields - cls._conditional if not hasattr(self, name)}
        if extra or missing:
            raise TypeError(f"{cls.__name__}: unclassified {sorted(extra)}, missing {sorted(missing)}")


class StateLayout(ManagedState[Snapshot], Protocol[Snapshot]):
    lifetime: ClassVar[Lifetime]


def validate_layout(record: StateLayout[Snapshot], lifetime: Lifetime) -> None:
    require_state(record)
    if getattr(record, "lifetime", None) is not lifetime:
        raise TypeError(f"{type(record).__name__} must have {lifetime.name} lifetime")
    record.validate_bindings()
