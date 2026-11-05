"""TileLang declarations used only while compiling contact kernels."""

import tilelang.language as T

from vertex_lab.contact.data import DATIterationData


class DATIterationNative(DATIterationData):
    _worlds, _extent = T.dynamic("worlds extent")
    Previous = T.Tensor((_worlds, _extent), "float32")
    Next = T.Tensor((_worlds, _extent), "float32")
    Caps = T.Tensor((_worlds, _extent), "float32")
