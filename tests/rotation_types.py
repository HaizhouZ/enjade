"""Precise protocols for SciPy rotation operations used in geometry tests."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class RotationValue(Protocol):
    def as_matrix(self) -> NDArray[np.float64]: ...
    def as_quat(self) -> NDArray[np.float64]: ...


class RotationVectorFactory(Protocol):
    def from_rotvec(
        self, value: np.ndarray[tuple[int, int], np.dtype[np.float64]], /
    ) -> RotationValue: ...


class RotationQuaternionFactory(Protocol):
    def from_quat(
        self, value: np.ndarray[tuple[int, int], np.dtype[np.float64]], /
    ) -> RotationValue: ...


class RotationApply(Protocol):
    def apply(
        self, vectors: np.ndarray[tuple[int, int], np.dtype[np.float64]], /
    ) -> NDArray[np.float64]: ...


class RotationMatrixValue(Protocol):
    def as_matrix(self) -> NDArray[np.float64]: ...


class RotationMatrixFactory(Protocol):
    def from_rotvec(
        self, value: list[float] | NDArray[np.float64], /
    ) -> RotationMatrixValue: ...


class QuaternionMatrixFactory(Protocol):
    def from_quat(self, value: NDArray[np.float64], /) -> RotationMatrixValue: ...


def rotation_matrix(
    factory: RotationMatrixFactory, value: list[float] | NDArray[np.float64]
) -> NDArray[np.float64]:
    return factory.from_rotvec(value).as_matrix()


def quaternion_matrix(
    factory: QuaternionMatrixFactory, value: NDArray[np.float64]
) -> NDArray[np.float64]:
    return factory.from_quat(value).as_matrix()
