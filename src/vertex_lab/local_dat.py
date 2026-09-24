"""DAT reference cache; first color (including prediction) starts a new interval."""

import torch
from .tile_dat_geometry import make_geometry_dat


class LocalDAT:
    def __init__(self, worlds, n, ni, nf, cap):
        self.geometry = torch.zeros((worlds, cap, 10), device="cuda")
        self.kernel = make_geometry_dat(worlds, n, ni, nf, cap)

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        self.kernel(i, f, d, factors, self.geometry, color)

    @property
    def bytes(self):
        return self.geometry.numel() * self.geometry.element_size()
