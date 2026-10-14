"""DAT preparation with short owner vectors and large packed world strides."""

# ruff: noqa: E402, E741
import sys

sys.path.insert(0, "src")
import torch
from vertex_lab.common.fields import Field
from vertex_lab.aot.kernel_api import retained_make_vectors as make_vectors
from vertex_lab.aot.kernel_api import retained_make_prepare as make_prepare
from vertex_lab.aot.kernel_api import retained_make_reset as make_reset

for W in (1, 8):
    n, bodies, ni, original_ni, nf = 8, 1, 1364236, 53516, 69716
    I = torch.zeros((W, ni), dtype=torch.int32, device="cuda")
    F = torch.zeros((W, nf), device="cuda")
    I[:, Field.vertex_body] = 64
    I[:, Field.reference] = 64
    I[:, Field.dat_gamma] = 100
    F[:, 100] = 0.85
    D = torch.zeros((W, n, 3), device="cuda")
    curve = torch.zeros((W, n, 5), device="cuda")
    table = torch.zeros((W, 1, 22), device="cuda")
    table[:, 0, 2] = 1
    for w in range(W):
        for v in range(n):
            F[w, 64 + 3 * v + 2] = 0.01 * (v + 1)
            curve[w, v, 2] = -0.1 * (w + 1)
            curve[w, v, 3] = 0.03 * (v + 1)
    previous = torch.zeros((W, n + bodies), device="cuda")
    next_ = torch.zeros_like(previous)
    caps = torch.zeros_like(previous)
    factors = torch.zeros((W, n), device="cuda")
    body_factor = torch.zeros((W, bodies), device="cuda")
    active = torch.zeros(W, dtype=torch.int32, device="cuda")
    header = torch.ones((W, original_ni), dtype=torch.int32, device="cuda")
    count = torch.ones((W, 3), dtype=torch.int32, device="cuda")
    sizes = torch.ones((W, 2), dtype=torch.int32, device="cuda")
    args = (I, F, D, curve, table, previous, next_, caps, factors, body_factor, active)
    config = dict(worlds=W, n=n, bodies=bodies, ni=ni, nf=nf, planes=1)
    outputs = (
        previous,
        next_,
        caps,
        factors,
        body_factor,
        active,
        header,
        count,
        sizes,
    )
    saved = [x.clone() for x in outputs]
    make_reset(W, original_ni, 16)(header, count, sizes)
    for mode in ("initialize", "planes", "publish"):
        make_vectors(**config, mode=mode)(*args)
    reference = [x.clone() for x in outputs]
    for x, y in zip(outputs, saved):
        x.copy_(y)
    make_prepare(**config, original_ni=original_ni, threads=32, empty_mesh=True)(
        *args, header, count, sizes
    )
    for x, y in zip(outputs, reference):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert (body_factor > 0).all() and (body_factor < 1).all()
    if W > 1:
        assert torch.unique(body_factor).numel() == W
    print(
        f"PASS W{W}: packed-stride compilation, exact plane caps/publication and independent worlds",
        flush=True,
    )
