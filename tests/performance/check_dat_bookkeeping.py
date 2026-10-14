"""Exact retained-DAT bookkeeping checks for packed worlds and tail vertices.

Run with tests/performance/run_precompiled.py and an updated artifact library.
"""

# ruff: noqa: E741
import torch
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
        assert torch.equal(t.view(torch.uint8), value.view(torch.uint8)), f"buffer {i}"


def run(worlds, n):
    cap, bodies = 32, 2
    header = max(f for f in vars(Field).values() if isinstance(f, int)) + 1
    ni, nf, extent = header + n, 8, n + bodies

    def ints(shape):
        return torch.full(shape, 7, dtype=torch.int32, device="cuda")

    def floats(shape):
        return torch.full(shape, 0.5, dtype=torch.float32, device="cuda")

    I = torch.zeros((worlds, ni), dtype=torch.int32, device="cuda")
    I[:, Field.dat_mask] = header
    F, D = floats((worlds, nf)), floats((worlds, n, 3))
    counts, sizes = ints((worlds, 3)), ints((worlds, 2))
    previous, next_, caps = [floats((worlds, extent)) for _ in range(3)]
    factors, body_factors = floats((worlds, n)), floats((worlds, bodies))
    active_count = ints((worlds,))
    vector_args = (
        I,
        F,
        D,
        floats((worlds, n, 5)),
        floats((worlds, 1, 22)),
        previous,
        next_,
        caps,
        factors,
        body_factors,
        active_count,
        floats((worlds, bodies, 7)),
        floats((worlds, bodies, 6)),
        0,
    )
    init_args = (I, counts, sizes, previous, next_, caps, active_count)
    reset = kernel("contact.retained_dat.integration.reset_program", (True,))
    initialize = kernel(
        "contact.retained_dat.tile_relative_accept.vectors_program", ("initialize", False)
    )

    def old_init():
        reset(I, counts, sizes)
        initialize(*vector_args)

    compare(
        old_init,
        lambda: kernel("contact.retained_dat.tile_initialize.initialize_program")(*init_args),
        list(init_args),
    )
    assert torch.all(counts[:, 2] == 7)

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
            kernel("contact.retained_dat.integration.header_program")(I, counts, cap)
            kernel("contact.retained_dat.tile_relative_accept.relax_program")(*args, passes)

        compare(
            old_accept,
            lambda: kernel("contact.retained_dat.tile_relative_accept.relax_count_program")(
                *args, counts, passes
            ),
            list(args) + [counts],
        )
        assert torch.all(I[:, Field.candidate_count] == cap)

    heads = ints((worlds, 4 * cap + 2))
    heads[:, 3 * cap : 4 * cap] = torch.arange(cap, device="cuda")
    control = ints((worlds, 4))
    control[0, 0] = 2147483647
    args = [
        I,
        F,
        floats((worlds, n, 3)),
        D,
        factors,
        counts,
        ints((worlds, cap, 2)),
        floats((worlds, 14)),
        ints((worlds, 2, cap)),
        ints((worlds, 4, cap)),
        floats((worlds, 4, cap)),
        floats((worlds, 16, cap)),
        floats((worlds, cap, 8)),
        ints((worlds, cap)),
        ints((worlds, cap)),
        ints((worlds,)),
        ints((worlds, cap)),
        control,
        ints((worlds, cap)),
        ints((worlds, cap)),
        torch.zeros((1, cap, worlds), dtype=torch.uint32, device="cuda"),
        ints((worlds, n + 1)),
        ints((worlds, n)),
        floats((1, n, 6, worlds)),
        floats((1, 4 * cap, 2, worlds)),
        ints((worlds, 4 * cap)),
        heads,
        floats((worlds, cap, 12)),
        floats((worlds, 1, 7)),
        floats((worlds, 1, 7)),
    ]
    counts[:, 2] = 8
    sizes.fill_(19)

    def separate_clear():
        kernel("contact.retained_dat.integration.reset_program", (False,))(I, counts, sizes)
        kernel("contact.tile_contact_slots.slot_stage_program", ("clear", 128, False))(
            *args, 0, 0, 1
        )

    compare(
        separate_clear,
        lambda: kernel(
            "contact.tile_contact_slots.slot_stage_program", ("clear_reset", 128, False)
        )(*args, 0, 0, 1),
        args + [sizes],
    )
    assert int(counts[0, 2]) == 10 and torch.all(counts[1:, 2] == 8)
    assert torch.all(sizes == 19)
    print(
        f"PASS packed W{worlds}, N{n}: exact init/accept/clear; overflow and cache preserved",
        flush=True,
    )


for worlds, n in ((1, 129), (8, 129), (8, 2025)):
    run(worlds, n)
