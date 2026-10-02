"""Independent radius binding and cached-geometry checks for the DAT experiment."""

import torch

from state_snapshot import snapshot, restore
from vertex_lab.fields import Field
from vertex_lab.retained_dat.tile_parallel_dat import make_parallel_dat


def check_incidence(batch):
    """Every active slot endpoint must be reachable by its native vertex apply."""
    w = batch.worlds[0]
    ints = batch.args[0].view(batch.size, w.ni)
    slots = batch.contact_slots.tensors
    for world in range(batch.size):
        count = int(batch.storage["count"][world, 1])
        rows = slots["rows"][world, :count].long()
        rows = rows[rows >= 0]
        vertices = slots["ids"][world, :, rows].flatten().long()
        codes = (4 * rows[None, :] + torch.arange(4, device="cuda")[:, None]).flatten()
        valid = vertices >= 0
        expected = vertices[valid] * (4 * w.cap) + codes[valid]
        start = int(w.header[Field.contact_offsets])
        offsets = ints[world, start : start + w.n + 1].long()
        degrees = offsets[1:] - offsets[:-1]
        torch.testing.assert_close(
            degrees, torch.bincount(vertices[valid], minlength=w.n)
        )
        start = int(w.header[Field.contact_inc])
        actual_codes = ints[world, start : start + int(offsets[-1])].long()
        actual = torch.repeat_interleave(torch.arange(w.n, device="cuda"), degrees)
        actual = actual * (4 * w.cap) + actual_codes
        assert torch.equal(actual.sort().values, expected.sort().values)


def audit(sim):
    b = sim.runtime_batches[0]
    p, w = b.nonlocal_step, b.worlds[0]
    owner = p.retained_dat
    cache = owner.batch.search_cache
    saved = snapshot(sim)
    W, n = b.size, w.n
    oracle = make_parallel_dat(
        W, n, owner.dat_ni, w.nf, owner.dat_capacity, prepare=True
    )
    factors = torch.ones_like(b.args[4].view(W, n))
    geometry = torch.empty_like(owner.geometry)
    errors = []

    def check():
        d = b.args[3].view(W, n, 3)
        assert torch.equal(d, p.trial - p.anchor)
        torch.testing.assert_close(owner.batch.search_motion, d.norm(dim=-1))
        factors.fill_(1)
        oracle(owner.dat_i, b.args[1].view(W, w.nf), d, factors, geometry, 0)
        actual = b.args[4].view(W, n)
        torch.testing.assert_close(actual, factors, rtol=1e-6, atol=1e-7)
        errors.append(float((actual - factors).abs().max()))

    # Keep anchor fixed and expand one actual proposal beyond cache coverage.
    p.anchor.copy_(p.q)
    p.trial.copy_(p.q)
    p.state("anchor_bind")
    owner.advance(reset=True)
    check()
    p.trial[:, 0, 0].add_(max(3 * cache.slack, 0.001))
    p.state("anchor_bind")
    owner.advance(reset=False)
    check()
    assert bool((cache.vertex_dirty[:, 0] != 0).all())
    assert torch.equal(owner.batch.search_delta[:, 0], (p.trial - p.anchor)[:, 0])
    restore(sim, saved)

    original = owner.advance

    def advance(reset):
        assert torch.equal(b.args[3].view(W, n, 3), p.trial - p.anchor)
        original(reset)
        check()

    def forbidden(*args, **kwargs):
        raise AssertionError("Dynamic radius route invoked MotionDAT or native search")

    owner.advance = advance
    p.motion_dat.prepare = forbidden
    b.refresh = forbidden

    def finish():
        owner.advance = original
        return dict(
            actual_displacement_checks=len(errors),
            cached_geometry_factor_max_error=max(errors),
            fixed_anchor_changed_trial=True,
            motiondat_and_extra_search_forbidden=True,
        )

    return finish
