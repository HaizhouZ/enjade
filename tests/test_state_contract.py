"""The structural state protocol also accepts implementations outside EnJade."""
import pytest

from enjade.common.state import Lifetime, StateRecord, binding_change, validate_layout


class Counter:
    def __init__(self, value: int):
        self.value = value

    def save_bindings(self) -> int:
        return self.value

    def restore_bindings(self, saved: int) -> None:
        self.value = saved

    def validate_bindings(self) -> None:
        if self.value < 0:
            raise ValueError("negative counter")


def test_structural_owner_and_atomic_validation():
    left, right = Counter(1), Counter(2)
    with binding_change(left, right):
        left.value = 4
    with pytest.raises(ValueError, match="negative"):
        with binding_change(left, right):
            left.value = 7
            right.value = -1
    assert (left.value, right.value) == (4, 2)


def test_incomplete_owner_rejected_before_entering():
    class WrongArity:
        def save_bindings(self):
            return ()

        def restore_bindings(self):
            pass

        def validate_bindings(self):
            pass

    for invalid in (object(), WrongArity()):
        with pytest.raises(TypeError), binding_change(invalid):
            pytest.fail("invalid transaction entered")


def test_storage_needs_lifetime_and_complete_fields():
    with pytest.raises(TypeError):
        class Unscoped(StateRecord):
            value: int

    class Buffers(StateRecord, lifetime=Lifetime.SOLVER):
        value: int

    with pytest.raises(TypeError):
        class BadChild(Buffers, lifetime=Lifetime.WORLD, conditional="typo"):
            pass

    data = Buffers()
    with pytest.raises(TypeError, match="missing.*value"):
        validate_layout(data, Lifetime.SOLVER)
    data.value = 1
    validate_layout(data, Lifetime.SOLVER)
    with pytest.raises(TypeError, match="WORLD"):
        validate_layout(data, Lifetime.WORLD)
    with pytest.raises(TypeError, match="unclassified.*forgotten"):
        with binding_change(data):
            data.forgotten = 3
    assert not hasattr(data, "forgotten")
