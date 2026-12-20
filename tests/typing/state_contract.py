"""Static contract tests. Each expected error becomes a failure if mypy stops rejecting it."""
from enjade.common.state import Lifetime, StateRecord, binding_change, validate_layout


class Counter:
    """Independent implementation with no base class and a typed snapshot."""

    def save_bindings(self) -> int:
        return 1

    def restore_bindings(self, saved: int) -> None:
        pass

    def validate_bindings(self) -> None:
        pass


class MissingRestore:
    def save_bindings(self) -> int:
        return 0

    def validate_bindings(self) -> None:
        pass


class WrongSnapshot(MissingRestore):
    def restore_bindings(self, saved: str) -> None:
        pass


class WrongSignature(MissingRestore):
    def restore_bindings(self, saved: int, extra: int) -> None:
        pass


class ValidLayout(StateRecord, lifetime=Lifetime.SOLVER):
    value: int


def check() -> None:
    with binding_change(Counter()):
        pass
    validate_layout(ValidLayout(), Lifetime.SOLVER)
    binding_change(MissingRestore())  # type: ignore[arg-type]
    binding_change(WrongSnapshot())  # type: ignore[misc]
    binding_change(WrongSignature())  # type: ignore[arg-type]
    validate_layout(Counter(), Lifetime.SOLVER)  # type: ignore[arg-type]
