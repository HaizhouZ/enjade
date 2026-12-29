"""Material correspondence on two independently subdivided triangle meshes."""

from dataclasses import dataclass

from enjade.common import runtime as gpu
from enjade.model.mesh import tensor


@dataclass(frozen=True, eq=False)
class SurfacePairs:
    """Two traces per interface triangle."""

    _faces: gpu.Tensor
    _shape: gpu.Tensor | None = None

    def __deepcopy__(self, memo):
        return self

    def __post_init__(self):
        object.__setattr__(self, "_faces", tensor(self._faces, gpu.int32))
        if self._shape is not None:
            object.__setattr__(self, "_shape", tensor(self._shape, "float64"))

    @property
    def faces(self):
        return self._faces.numpy()

    @property
    def shape(self):
        return None if self._shape is None else self._shape.numpy()
