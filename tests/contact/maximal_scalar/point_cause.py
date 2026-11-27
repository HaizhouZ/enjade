"""Replay a chosen subset of the original point DAT projections at impact."""

import numpy as np
from impact_system import capture_contact_rows


def observe(solver, gpu, out, window, vertices, clock, rhs95):
    state = solver.integration
    ns = solver.assembly.data.soft
    (projection,) = solver.point_calls
    excluded = None if vertices is None else np.setdiff1d(np.arange(ns), vertices)
    accept = solver.accept
    rhs = solver.pcg.solve
    states, loads = [], []
    dat = solver.dat
    advance = dat.advance
    geometry = {}

    def advance_and_trace(reset):
        advance(reset)
        if clock() != (12, 20):
            return
        from vertex_lab.common.fields import Field

        cand = dat.candidates
        header = cand.I.numpy()[0]
        count = int(header[Field.candidate_count])
        off = header[Field.dat_candidates]
        ids = header[off : off + 5 * count].reshape(-1, 5)
        keep = (ids[:, 1:] == 117).any(axis=1)
        geometry.update(
            ids=ids[keep],
            coeff=cand.Coefficients[0, :count].numpy()[keep],
            owner=header[
                header[Field.vertex_body] : header[Field.vertex_body]
                + state.anchor.shape[1]
            ],
            gam=state.scalars.numpy()[0, header[Field.dat_gamma]],
            x=dat.iteration.Next.numpy()[0],
            caps=dat.iteration.Caps.numpy()[0],
        )
        geometry["recovered"] = solver.contact.inputs.numpy()[
            0, geometry["slots"], 17:20
        ]
        np.savez_compressed(out / "last-rows.npz", **geometry)

    dat.advance = advance_and_trace

    def point():
        frame, outer = clock()
        if not window[0] <= 100 * frame + outer <= window[1]:
            return
        if excluded is None:
            projection()
        else:
            delta = state.displacement.numpy()
            factors = state.factors.numpy()
            projection()
            after = state.displacement.numpy()
            scale = state.factors.numpy()
            after[0, excluded] = delta[0, excluded]
            scale[0, excluded] = factors[0, excluded]
            state.displacement.copy_(gpu.tensor(after))
            state.factors.copy_(gpu.tensor(scale))

    def accepted(reset):
        frame, outer = clock()
        if frame in (10, 11, 12, 13):
            start = state.anchor.numpy()[0].copy()
            trial = state.trial.numpy()[0].copy()
            accept(reset)
            states.append((start, trial, state.anchor.numpy()[0].copy()))
        else:
            accept(reset)

    def solve():
        # scene_motion's PCG wrapper increments the outer number immediately inside rhs().
        frame, prev = clock()
        if 10 <= frame <= 13:
            fy = ty = 0.0
            rows = capture_contact_rows(solver, frame, prev + 1)
            for row in rows:
                w = sum(iw for v, iw in zip(row["ids"], row["w"]) if v == 95)
                f, n = np.array(row["force"]), np.array(row["normal"])
                fy += w * f[1]
                ty += w * (f - n * (n @ f))[1]
            if (frame, prev + 1) == (12, 20):
                h = solver.contact.history
                count = int(state.status.numpy()[0, 1])
                slots = h.rows.numpy()[0, :count]
                slots = slots[slots >= 0]
                packets = solver.contact.inputs.numpy()[0, slots]
                geometry.update(
                    slots=slots,
                    mesh_ids=packets[:, :4].view(np.int32),
                    weights=packets[:, 4:8],
                    normals=h.state.numpy()[0, slots, 4:7],
                )
                if rhs95 is not None:
                    solver.assembly.data.rhs[286:287].copy_(
                        gpu.tensor(np.array([rhs95], np.float32))
                    )
            loads.append(
                (frame, prev + 1, solver.assembly.data.rhs.numpy()[3 * 95 + 1], fy, ty)
            )
        rhs()

    solver.point_calls = (point,)
    solver.accept = accepted
    solver.pcg.solve = solve

    def finish():
        np.savez_compressed(out / "point-cause.npz", states=states, loads=loads)

    return finish
