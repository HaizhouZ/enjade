"""Host-only ownership and layout contracts. No device accesses or launches."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Protocol, TypedDict

from kCuteDSL.contracts import ContractBase, ensure, host_contract, invariant, require

from enjade.core.entity import Entity, local_range

if TYPE_CHECKING:
    from enjade.backend import runtime as gpu
    from enjade.core.domain import DomainKind, MotionSamples


def matches(value: object, expected: type | tuple[type, ...]) -> bool:
    """Check externally supplied values even when callers omit static analysis."""
    return isinstance(value, expected)


def setting_value(
    value: object, expected: type | tuple[type, ...], message: str
) -> None:
    """Validate a configuration value, preserving the public ValueError contract."""
    if isinstance(value, expected):
        return
    raise ValueError(message)


class SampleProvider(Protocol):
    def motion_samples(self) -> MotionSamples: ...


class ReactionReceiver(Protocol):
    def bind_feedback(self, force: gpu.Tensor, /) -> gpu.BoundLaunch: ...


def _bound_channels[State](self: Domain[State]) -> bool:
    return bool(self.fields) and self.fields.keys() <= self.channels


def _has_channel[State](self: Domain[State], channel: str) -> bool:
    return channel in self.channels and channel in self.fields


def _owns_samples[State](
    self: Domain[State], result: MotionSamples, channel: str
) -> bool:
    return result is self.fields[channel]


def _active_channels(self: Interaction, active: frozenset[str]) -> bool:
    return bool(active) and active <= self.channels


@invariant(_bound_channels, error=ValueError)
class Domain[State](ContractBase):
    """Bind one material owner to its committed views for a whole generation."""

    kind: ClassVar[DomainKind]
    channels: ClassVar[frozenset[str]]
    entities: tuple[Entity, ...]

    def __init__(self, state: State, entities: Iterable[Entity]):
        self._state = state
        self._fields = MappingProxyType(dict(self._motion(state)))
        self.entities = tuple(e for e in entities if e.field in self._fields)
        for e in self.entities:
            n = len(self._fields[e.field].positions)
            if e.span.step not in (None, 1):
                raise ValueError("Entity storage must be contiguous")
            local_range(
                e.span.start or 0, n if e.span.stop is None else e.span.stop, 0, n
            )

    @abstractmethod
    def _motion(self, state: State) -> Mapping[str, MotionSamples]: ...

    @property
    def state(self) -> State:
        return self._state

    @property
    def fields(self) -> Mapping[str, MotionSamples]:
        return self._fields

    @host_contract
    @require(_has_channel, error=KeyError)
    @ensure(_owns_samples)
    def samples(self, channel: str) -> MotionSamples:
        return self.fields[channel]


class Interaction(ContractBase):
    """Only the composition root can assign a coupling its participating fields."""

    channels: ClassVar[frozenset[str]]

    @property
    @abstractmethod
    def history(self) -> object:
        """The material-specific history exposed to the world."""
        ...

    @host_contract
    @require(_active_channels, error=ValueError)
    def __init__(self, active: frozenset[str]) -> None:
        self.endpoints = active


class DATReport(TypedDict, total=False):
    dat_solver: str
    geometry: str
    accd_eta: float
    accd_max_iter: int
    counts: list[dict[str, int]]
    toi_and_reduce_us: list[float]
    cloth_final_lp: str
    joint_columns: int
    hybrid_joint_solver: str | None
    final_simplex_backend: str
    intermediate_inequality_elimination: bool
    lp_coordinates: str | None
    lp_objective: str
    final_dual_scheduler: bool
    hybrid_dat_backend: str
    intermediate_block_jacobi_sweeps: int
    local_upper_bound_pass: bool
    explicit_final_upper_bound_pass: bool
    section_projection: bool
    grid_preclip: bool
    final_direct_passes: dict[str, int]
    final_dual: list[int]
    final_route: str
    final_rows: int
    selected_endpoints: int
    final_columns: int
    final_motion: str
    primitive_pair_rows: bool
    unfolded_retry_stats: object
    motion_rows: int
    joint_rows: int
    plane_rows: int
    lp_columns: int
    rigid_columns: int
