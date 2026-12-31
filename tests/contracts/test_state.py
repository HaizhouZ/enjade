"""The structural state protocol also accepts implementations outside EnJade."""

from types import new_class

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from enjade.core.state import Lifetime, StateRecord, binding_change, validate_layout


class Counter:
    def __init__(self, value: int, restores: list["Counter"]) -> None:
        self.restores = restores
        self.value = value

    def save_bindings(self) -> int:
        return self.value

    def restore_bindings(self, saved: int) -> None:
        self.restores.append(self)
        self.value = saved

    def validate_bindings(self) -> None:
        if self.value < 0:
            raise ValueError("negative counter")


@given(st.integers(1, 16), st.lists(st.integers(-1, 15), min_size=1, max_size=20))
@example(2, [-1, 1, 0, -1])
def test_structural_owner_and_atomic_validation(count: int, operations: list[int]):
    restores: list[Counter] = []
    owners = [Counter(i, restores) for i in range(count)]
    commits = 0
    for failure in operations:
        restores.clear()
        try:
            with binding_change(*owners):
                for owner in owners:
                    owner.value += 1
                if failure >= 0:
                    owners[failure % count].value = -1
        except ValueError as error:
            assert restores == owners[::-1]
            assert failure >= 0 and str(error) == "negative counter"
        else:
            assert failure < 0 and not restores
            commits += 1
        assert [owner.value for owner in owners] == list(
            range(commits, commits + count)
        )


def test_storage_needs_lifetime_and_complete_fields():
    with pytest.raises(TypeError):
        new_class("Unscoped", (StateRecord,))

    class Buffers(StateRecord, lifetime=Lifetime.SOLVER):
        value: int

    with pytest.raises(TypeError):
        new_class(
            "BadChild", (Buffers,), {"lifetime": Lifetime.WORLD, "conditional": "typo"}
        )

    data = Buffers()
    with pytest.raises(TypeError, match="missing.*value"):
        validate_layout(data, Lifetime.SOLVER)
    data.value = 1
    validate_layout(data, Lifetime.SOLVER)
    with pytest.raises(TypeError, match="WORLD"):
        validate_layout(data, Lifetime.WORLD)
    with (
        pytest.raises(TypeError, match="unclassified.*forgotten"),
        binding_change(data),
    ):
        vars(data)["forgotten"] = 3
    assert not hasattr(data, "forgotten")
