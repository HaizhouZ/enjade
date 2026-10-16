"""DAT preparation with short owner vectors and large packed world strides."""

# ruff: noqa: E402, E741
import sys

sys.path.insert(0, "src")
from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind
from vertex_lab.common.fields import Field
from vertex_lab.common import runtime as rt
import numpy as np

for W in (1, 8):
    n, bodies, ni, original_ni, nf = 8, 1, 1364236, 53516, 69716
    I = rt.zeros((W, ni), dtype=rt.int32, device="cuda")
    F = rt.zeros((W, nf), device="cuda")
    I[:, Field.vertex_body] = 64
    I[:, Field.reference] = 64
    I[:, Field.dat_gamma] = 100
    F[:, 100] = 0.85
    D = rt.zeros((W, n, 3), device="cuda")
    curve = rt.zeros((W, n, 5), device="cuda")
    table = rt.zeros((W, 1, 22), device="cuda")
    table[:, 0, 2] = 1
    for w in range(W):
        for v in range(n):
            F[w, 64 + 3 * v + 2] = 0.01 * (v + 1)
            curve[w, v, 2] = -0.1 * (w + 1)
            curve[w, v, 3] = 0.03 * (v + 1)
    previous = rt.zeros((W, n + bodies), device="cuda")
    next_ = rt.zeros_like(previous)
    caps = rt.zeros_like(previous)
    factors = rt.zeros((W, n), device="cuda")
    body_factor = rt.zeros((W, bodies), device="cuda")
    active = rt.zeros(W, dtype=rt.int32, device="cuda")
    header = rt.ones((W, original_ni), dtype=rt.int32, device="cuda")
    count = rt.ones((W, 3), dtype=rt.int32, device="cuda")
    sizes = rt.ones((W, 2), dtype=rt.int32, device="cuda")
    pose = rt.zeros((W, bodies, 7))
    motion = rt.zeros((W, bodies, 6))
    args = (
        I,
        F,
        D,
        curve,
        table,
        previous,
        next_,
        caps,
        factors,
        body_factor,
        active,
        pose,
        motion,
    )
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
    load_kernel("contact.dat_accept.initialize_program")(
        header, count, sizes, previous, next_, caps, active
    )
    for mode in ("initialize", "planes", "publish"):
        bind(
            load_kernel(
                "contact.dat_accept.vectors_program",
                mode,
                config.get("analytic", False),
            ),
            scalars=(config["planes"],),
        )(*args)
    reference = [x.clone() for x in outputs]
    for x, y in zip(outputs, saved):
        x.copy_(y)
    bind(
        load_kernel(
            "contact.dat_accept.prepare_program",
            32,
            True,
            config.get("analytic", False),
        ),
        scalars=(config["planes"],),
    )(*args[:11], header, count, sizes, *args[11:])
    for x, y in zip(outputs, reference):
        np.testing.assert_allclose(x.numpy(), y.numpy(), rtol=0, atol=0)
    assert (body_factor.numpy() > 0).all() and (body_factor.numpy() < 1).all()
    if W > 1:
        assert np.unique(body_factor.numpy()).size == W
    print(
        f"PASS W{W}: packed-stride compilation, exact plane caps/publication and independent worlds",
        flush=True,
    )

    # Disabling rigid DAT releases rigid/plane motion, including shared prepare.
    I[:, Field.rigid_dat_disabled] = 1
    bind(
        load_kernel("contact.dat_accept.prepare_program", 32, True, False),
        scalars=(1,),
    )(*args[:11], header, count, sizes, *args[11:])
    np.testing.assert_array_equal(body_factor.numpy(), np.ones((W, bodies)))
    # The same switch must not disable soft/plane truncation.
    I[:, 64 : 64 + n] = -1
    I[:, Field.soft_vertex_count] = n
    D[:, :, 2] = -0.2
    bind(
        load_kernel("contact.dat_accept.prepare_program", 32, True, False),
        scalars=(1,),
    )(*args[:11], header, count, sizes, *args[11:])
    assert (factors.numpy() > 0).all() and (factors.numpy() < 1).all()
    print(f"PASS W{W}: rigid DAT off leaves soft/plane acceptance active")
