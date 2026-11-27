"""Independent FP64 check of the material-point endpoint law on the impact frame."""

import json
import numpy as np


def observe(s, out):
    original = s.finish_outer
    number = 0
    results = []

    def finish():
        nonlocal number
        number += 1
        if (number - 1) // 20 != 11:
            original()
            return
        h, g = s.contact.history, s.integration
        count = int(g.status.numpy()[0, 1])
        slots = h.rows.numpy()[0, :count]
        ids = h.ids.numpy()[0].T[slots]
        w = h.weights.numpy()[0].T[slots].astype(float)
        assert not np.any((ids < 0) & (w != 0))
        ids = ids.clip(min=0)
        n = h.state.numpy()[0, slots, 4:7].astype(float)
        mu = h.data.numpy()[0, 12, slots].astype(float)
        pack = s.contact.inputs.numpy()[0, slots].astype(float)
        old = g.trial.numpy()[0].astype(float)
        original()
        qs = g.trial.numpy()[0].astype(float)
        qa = g.anchor.numpy()[0].astype(float)
        actual = h.state.numpy()[0, slots, :3].astype(float)
        K = pack[:, 11:17][:, [[0, 1, 2], [1, 3, 4], [2, 4, 5]]]

        def frozen(x):
            delta = np.einsum("ri,rij->rj", w, (x - old)[ids])
            return pack[:, 8:11] - np.einsum("rij,rj->ri", K, delta)

        raw = frozen(qs)
        accepted = frozen(qa)
        normal = (raw * n).sum(1)
        ft = raw - normal[:, None] * n
        accepted_t = accepted - (accepted * n).sum(1)[:, None] * n
        radius = np.minimum(
            mu * np.maximum(normal, 0), np.linalg.norm(accepted_t, axis=1)
        )
        expected = (
            np.maximum(normal, 0)[:, None] * n
            + ft
            * np.minimum(1, radius / np.maximum(np.linalg.norm(ft, axis=1), 1e-30))[
                :, None
            ]
        )
        err = np.linalg.norm(actual - expected, axis=1)
        fn = (actual * n).sum(1)
        excess = np.linalg.norm(actual - fn[:, None] * n, axis=1) - mu * fn
        results.append(
            dict(
                outer=1 + (number - 1) % 20,
                rows=count,
                max_error_N=err.max(initial=0),
                max_cone_excess_N=excess.max(initial=0),
                max_force_N=np.linalg.norm(actual, axis=1).max(initial=0),
            )
        )

    s.finish_outer = finish

    def save():
        (out / "row-oracle.json").write_text(json.dumps(results, indent=2))

    return save
