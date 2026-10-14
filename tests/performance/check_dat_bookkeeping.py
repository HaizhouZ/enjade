"""Exact retained-DAT bookkeeping checks for packed worlds and tail vertices.

Run with tests/performance/run_precompiled.py and an updated artifact library.
"""

# ruff: noqa: E741
from vertex_lab.common import runtime as rt
import numpy as np

from vertex_lab.aot.dispatch import runtime_library
from vertex_lab.common.fields import Field

library = runtime_library()


def kernel(operation, choices=()):
    return library.resolve(operation, tuple(choices))


def compare(reference, candidate, tensors):
    saved = [t.clone() for t in tensors]
    reference()
    expected = [t.clone() for t in tensors]
    for t, value in zip(tensors, saved):
        t.copy_(value)
    candidate()
    for i, (t, value) in enumerate(zip(tensors, expected)):
        # Cleared64-bit carrier sentinels occupy float storage as all-one bits.
        # Compare representation, including those intentional NaN bit patterns.
        assert np.array_equal(
            np.asarray(t.view(rt.uint8)), np.asarray(value.view(rt.uint8))
        ), f"buffer {i}"


def run(worlds, n):
    cap, bodies = 32, 2
    header = max(f for f in vars(Field).values() if isinstance(f, int)) + 1
    ni, nf, extent = header + n, 8, n + bodies

    def ints(shape):
        return rt.full(shape, 7, dtype=rt.int32, device="cuda")

    def floats(shape):
        return rt.full(shape, 0.5, dtype=rt.float32, device="cuda")

    I = rt.zeros((worlds, ni), dtype=rt.int32, device="cuda")
    I[:, Field.dat_mask] = header
    F = floats((worlds, nf))
    counts, sizes = ints((worlds, 3)), ints((worlds, 2))
    previous, next_, caps = [floats((worlds, extent)) for _ in range(3)]
    factors, body_factors = floats((worlds, n)), floats((worlds, bodies))
    active_count = ints((worlds,))
    init_args = (I, counts, sizes, previous, next_, caps, active_count)
    kernel("contact.dat_accept.initialize_program")(*init_args)
    assert np.all((np.asarray(counts[:, :2]) == np.asarray(0))) and np.all(
        (np.asarray(counts[:, 2]) == np.asarray(7))
    )
    assert np.all((np.asarray(sizes) == np.asarray(0))) and np.all(
        (np.asarray(previous) == np.asarray(0))
    )
    assert np.all((np.asarray(next_) == np.asarray(1))) and np.all(
        (np.asarray(caps) == np.asarray(1))
    )
    assert np.all((np.asarray(active_count) == np.asarray(0)))
    assert np.all((np.asarray(I[:, Field.contact_count]) == np.asarray(0)))
    assert np.all((np.asarray(I[:, Field.candidate_count]) == np.asarray(0)))

    # Live counts must clamp, and the zero-active-pair case must still publish.
    counts[:, 0] = cap + 5
    coefficients, active = floats((worlds, cap, 8)), ints((worlds, cap))
    active_count.zero_()
    args = (
        I,
        F,
        coefficients,
        previous,
        next_,
        caps,
        active,
        active_count,
        factors,
        body_factors,
    )
    for passes in (1, 2):

        def old_accept():
            kernel("contact.dat_accept.header_program")(I, counts, cap)
            kernel("contact.dat_accept.relax_program", (False,))(*args, passes)

        compare(
            old_accept,
            lambda: kernel("contact.dat_accept.relax_program", (True,))(
                *args, counts, passes
            ),
            list(args) + [counts],
        )
        assert np.all((np.asarray(I[:, Field.candidate_count]) == np.asarray(cap)))

    heads = ints((worlds, 4 * cap + 2))
    heads[:, 3 * cap : 4 * cap] = np.arange(cap, dtype=np.int32)[None]
    control = ints((worlds, 4))
    control[0, 0] = 2147483647
    degrees, cursor = ints((worlds, n + 1)), ints((worlds, n))
    counts[:, 2] = 8
    sizes.fill_(19)

    kernel("contact.contact_slots.slot_stage_program", ("clear_reset", 128, False))(
        I, counts, control, degrees, cursor, 1
    )
    assert np.all((np.asarray(counts[:, :2]) == np.asarray(0)))
    assert int(control[0, 0]) == 2147483647 and np.all(
        (np.asarray(control[1:, 0]) == np.asarray(8))
    )
    assert np.all((np.asarray(control[:, 1]) == np.asarray(7))) and np.all(
        (np.asarray(control[:, 2:]) == np.asarray(0))
    )
    assert np.all((np.asarray(I[:, header:]) == np.asarray(0)))
    assert np.all((np.asarray(degrees) == np.asarray(0))) and np.all(
        (np.asarray(cursor) == np.asarray(0))
    )
    assert np.all(
        (np.asarray(heads[:, 3 * cap : 4 * cap]) == np.arange(cap, dtype=np.int32))
    )
    assert int(counts[0, 2]) == 10 and np.all(
        (np.asarray(counts[1:, 2]) == np.asarray(8))
    )
    assert np.all((np.asarray(sizes) == np.asarray(19)))
    print(
        f"PASS packed W{worlds}, N{n}: exact init/accept/clear; overflow and cache preserved",
        flush=True,
    )


for worlds, n in ((1, 129), (8, 129), (8, 2025)):
    run(worlds, n)
