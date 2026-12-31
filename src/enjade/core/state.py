"""Structural contracts for host bindings. No device reads or kernel dependencies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from enum import Enum, auto
from inspect import get_annotations
from typing import ClassVar, Protocol, TypeVar

Snapshot = TypeVar("Snapshot")


class ManagedState(Protocol[Snapshot]):
    """A binding transaction must be able to round-trip the same snapshot type."""

    def save_bindings(self) -> Snapshot: ...
    def restore_bindings(self, saved: Snapshot, /) -> None: ...
    def validate_bindings(self) -> None: ...


@contextmanager
def binding_change[Snapshot](*owners: ManagedState[Snapshot]) -> Generator[None]:
    """Validate before publication. Restore host references in reverse order.

    Stage new buffers privately. A snapshot cannot undo writes to live GPU memory.
    """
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
        if type(lifetime) is not Lifetime:
            raise TypeError(f"{cls.__name__} needs a Lifetime")
        cls.lifetime = lifetime
        fields = set(get_annotations(cls))
        optional = set(conditional.split())
        for base in cls.__bases__:
            if issubclass(base, StateRecord) and base is not StateRecord:
                fields.update(base._fields)
                optional.update(base._conditional)
        if optional - fields:
            raise TypeError(
                f"{cls.__name__}: unknown conditional fields {sorted(optional - fields)}"
            )
        cls._fields = frozenset(fields)
        cls._conditional = frozenset(optional)

    def validate_bindings(self) -> None:
        cls = type(self)
        extra = vars(self).keys() - cls._fields - {"__orig_class__"}
        missing = {
            name for name in cls._fields - cls._conditional if not hasattr(self, name)
        }
        if extra or missing:
            raise TypeError(
                f"{cls.__name__}: unclassified {sorted(extra)}, missing {sorted(missing)}"
            )


class StateLayout(ManagedState[Snapshot], Protocol[Snapshot]):
    lifetime: ClassVar[Lifetime]


def validate_layout[Snapshot](
    record: StateLayout[Snapshot], lifetime: Lifetime
) -> None:
    if getattr(record, "lifetime", None) is not lifetime:
        raise TypeError(f"{type(record).__name__} must have {lifetime.name} lifetime")
    record.validate_bindings()
