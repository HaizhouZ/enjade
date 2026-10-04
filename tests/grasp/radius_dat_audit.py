"""Independent radius binding and cached-geometry checks for the DAT experiment."""

import torch
import numpy as np

from state_snapshot import snapshot, restore
from vertex_lab.fields import Field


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
    errors = []

    def check():
        d = b.args[3].view(W, n, 3)
        assert torch.equal(d, p.trial - p.anchor)
        torch.testing.assert_close(owner.batch.search_motion, d.norm(dim=-1))
        actual = b.args[4].view(W, n)
        assert not w.model.bodies, "This audit uses soft-only factor indexing"
        for world in range(W):
            ii = owner.dat_i[world].cpu().numpy()
            count, offset = (
                int(ii[Field.candidate_count]),
                int(ii[Field.dat_candidates]),
            )
            pairs = ii[offset : offset + 5 * count].reshape(-1, 5)
            coefficients = (
                owner.relative_accept.coefficients[world, :count]
                .cpu()
                .numpy()
                .astype(float)
            )
            caps = owner.relative_accept.caps[world].cpu().numpy().astype(float)
            alpha = np.zeros(n)
            for _ in range(owner.relative_accept.passes):
                result = caps.copy()
                for h in range(4):
                    use = (pairs[:, 0] != 0) | (h < 3)
                    selected = pairs[use]
                    a = np.where(selected[:, 0] == 0, 0, h // 2)
                    z = np.where(selected[:, 0] == 0, h + 1, 2 + h % 2)
                    rows = np.arange(len(selected))
                    ia, iz = selected[rows, 1 + a], selected[rows, 1 + z]
                    coeff = coefficients[use]
                    ca, cz = coeff[rows, 4 + a], coeff[rows, 4 + z]
                    closing = np.maximum(-ca, 0) + np.maximum(-cz, 0)
                    bound = np.minimum(
                        1,
                        (
                            w.model.contact.dat_gamma * coeff[:, h]
                            + np.maximum(ca, 0) * alpha[ia]
                            + np.maximum(cz, 0) * alpha[iz]
                        )
                        / np.maximum(closing, 1e-300),
                    )
                    np.minimum.at(result, ia[ca < 0], bound[ca < 0])
                    np.minimum.at(result, iz[cz < 0], bound[cz < 0])
                assert np.all(result + 1e-7 >= alpha)
                alpha = result
            gpu = actual[world].cpu().numpy()
            np.testing.assert_allclose(gpu, alpha, rtol=2e-6, atol=2e-7)
            errors.append(float(np.max(abs(gpu - alpha))))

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
        raise AssertionError("Dynamic radius route invoked extra native search")

    owner.advance = advance
    b.refresh = forbidden

    def finish():
        owner.advance = original
        return dict(
            actual_displacement_checks=len(errors),
            cached_geometry_factor_max_error=max(errors),
            fixed_anchor_changed_trial=True,
            extra_search_forbidden=True,
        )

    return finish
