"""Read-only snapshots bracketing the impact solve with the actual DAT and force update."""

import numpy as np


def attach(s, out, search, current_frame):
    g, h = s.integration, s.contact.history
    finish = s.finish_outer
    calls = 0

    def observe():
        nonlocal calls
        calls += 1
        frame = current_frame()
        outer = (calls - 1) % 20 + 1
        if frame not in (11, 12, 13, 200):
            return finish()
        count = int(g.status.numpy()[0, 1])
        slots = h.rows.numpy()[0, :count]
        slots = slots[slots >= 0]
        pack = s.contact.inputs.numpy()[0, slots]
        snapshot = dict(
            slots=slots,
            ids=pack[:, :4].view(np.int32),
            weights=pack[:, 4:8],
            data=h.data.numpy()[0].T[slots],
            old=h.state.numpy()[0, slots],
            F=pack[:, 8:11],
            H=pack[:, 11:17],
            compliance=s.contact.compliance.numpy()[0, slots],
            st=s.contact.tangent_compliance.numpy()[0, slots],
            plane_old=s.plane.data.state.numpy(),
            plane_active=s.plane.data.active.numpy(),
            trial=g.trial.numpy()[0],
            anchor=g.anchor.numpy()[0],
        )
        finish()
        np.savez_compressed(
            out / f"stage-{frame}-{outer}.npz",
            **snapshot,
            stats=search.stats.numpy()[0],
            trial1=g.trial.numpy()[0],
            anchor1=g.anchor.numpy()[0],
            new=s.contact.inputs.numpy()[0, slots, 17:20],
        )

    s.finish_outer = observe


def trace_frame_history(s, out, frame):
    """Observe the persistent cloth/lower-plate pair on either side of commit and warmstart."""
    from vertex_lab.common.fields import Field
    from vertex_lab.model.data import TransitionPhase

    g, h = s.integration, s.contact.history
    pair = np.array([95, 125, 127, 128])

    def snapshot(stage):
        ids = h.ids.numpy()[0].T
        (slot,) = np.flatnonzero((ids == pair).all(axis=1))
        at = int(g.integers.numpy()[0, Field.old_q])
        old = g.scalars.numpy()[0, at:at + 3 * g.positions.shape[1]].reshape(-1, 3)
        np.savez(out / f"boundary-{stage}.npz", slot=slot, ids=ids[slot],
                 history=h.state.numpy()[0, slot], ref=h.data.numpy()[0, :3, slot],
                 weights=h.weights.numpy()[0, :, slot], old=old[pair], q=g.positions.numpy()[0, pair],
                 anchor=g.anchor.numpy()[0, pair], trial=g.trial.numpy()[0, pair], velocity=g.velocity.numpy()[0, pair])

    def before_commit():
        if frame() == 12:
            snapshot("before-commit")

    def after_commit():
        if frame() == 12:
            snapshot("after-commit")

    key = TransitionPhase.COMMIT
    s.transitions[key] = (before_commit, *s.transitions[key], after_commit)
    refresh = s.refresh_outer

    def observed_refresh(first):
        wanted = frame() == 13 and first
        if wanted:
            snapshot("before-warmstart")
        refresh(first)
        if wanted:
            snapshot("after-warmstart")

    s.refresh_outer = observed_refresh
