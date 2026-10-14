"""DAT reference cache; first color (including prediction) starts a new interval."""

import torch
from vertex_lab.aot.kernel_api import make_parallel_dat


class LocalDAT:
    def __init__(self, worlds, n, ni, nf, cap):
        self.geometry = torch.zeros((worlds, cap, 10), device="cuda")
        self.prepared = False
        self.first_kernel = make_parallel_dat(worlds, n, ni, nf, cap, prepare=True)
        self.later_kernel = make_parallel_dat(worlds, n, ni, nf, cap)

    def __call__(self, i, f, q, d, factors, lam, ks, color):
        kernel = (
            self.first_kernel if color == 0 and not self.prepared else self.later_kernel
        )
        kernel(i, f, d, factors, self.geometry, color)

    @property
    def bytes(self):
        return self.geometry.numel() * self.geometry.element_size()
