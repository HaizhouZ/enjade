"""Isolate the motion in the existing shared-simplex videos."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import numpy as np
import shared_scenes as sc


def run(case, out, frames=None, search_capacity=None, audit_search=False, audit_support=False, point_window=None, point_vertices=None, point_rhs95=None, hold_load=None, hold_native=False, drop_offset_mm=0., warm_rebase=False, warm_live=False, against_strict=False, warm_resident=False):
    out.mkdir(parents=True, exist_ok=False)
    g1 = case.startswith("g1")
    source = sc.G1 if g1 else sc.SANDWICH
    model = sc.fr.Model.load(source)
    meta = json.loads(str(sc.oracle.read(source)["metadata"]))
    if case == "sandwich-no-friction":
        model.contact.friction = 0.0
    if case == "sandwich-low-friction":
        model.contact.friction = 0.15
    if case == "sandwich-low-drop" or drop_offset_mm:
        height_change = -0.05 if case == "sandwich-low-drop" else 0.001 * drop_offset_mm
        model.bodies[1].translation[2] += height_change
        model.rest[np.asarray(model.data.vertex_body) == 1, 2] += height_change
    cartesian = case in ("sandwich-cartesian", "sandwich-cartesian-shadow", "sandwich-cartesian-matched", "sandwich-cartesian-direct-matched", "sandwich-cartesian-warm-matched", "sandwich-cartesian-warm-impact", "sandwich-cartesian-warm-scalar")
    tight = cartesian or case in ("sandwich-tight-tangent", "sandwich-diameter-tangent")
    tangent_search = tight or case in ("sandwich-retain-tangent", "sandwich-tangent-coverage")
    binding = nullcontext()
    if tight:
        from point_support import search_kernels
        # This native specialization exploits the global horizontal plane.
        support_library = "diameter_support"
        if case == "sandwich-tight-tangent":
            np.testing.assert_array_equal(np.asarray(sc.oracle.read(source)["planes"])[:, :3], [[0, 0, 1]])
            support_library = "point_support"
        if cartesian:
            support_library = "box_support"
        support_dir = sc.ROOT / "build/checks/point-support"
        binding = search_kernels(support_dir, support_library)
    if search_capacity is None:
        search_capacity = 4096 if g1 else 16384
        if tangent_search and not cartesian and case != "sandwich-tight-tangent":
            search_capacity = 65536
    if search_capacity <= 0:
        raise ValueError("Search capacity must be positive")
    dt = (0.02 if g1 else 0.01) / (2 if case.endswith("half-step") else 1)
    with binding:
        sim = sc.fr.Simulation(
            [model],
            dt=dt,
            sweeps=20,
            gravity=(0, 0, -9.81),
            cache_capacity=search_capacity,
            solver_options=sc.fr.SolverSettings(
                inner=10,
                linesearch=not g1,
                joint_dat=g1,
                dat_max_passes=8,
                affine_bodies=True,
            ),
        )
    recovery_modes = {
        "sandwich-post-trial": 0,
        "sandwich-commit-full": 4,
        "sandwich-post-bound": 6,
        "sandwich-bound-audit": 6,
    }
    recovery_case = case in recovery_modes
    sources = [__file__, source, sc.BACKEND, sc.ASSEMBLY]
    force_modes = {"sandwich-force-control-residual": 0., "sandwich-force-bulk-residual": 1., "sandwich-force-stick-residual": .01}
    replay_cartesian = case == "sandwich-cartesian-replay"
    diagnose_cartesian = case.startswith("sandwich-cartesian-cause")
    if cartesian or replay_cartesian or case == "sandwich-cartesian-timing" or diagnose_cartesian:
        from cartesian_points import CartesianPoints, LIBRARY, SOURCES
        sources.extend([*SOURCES, LIBRARY])
    if case in ("sandwich-cartesian-warm-matched","sandwich-cartesian-warm-impact", "sandwich-cartesian-warm-scalar"):
        warm_library = LIBRARY.with_name("libcartesian_warm_rebase.so" if warm_rebase else "libcartesian_warm.so")
        if warm_resident:
            sources.append(warm_library)
            warm_library = LIBRARY.with_name("libcartesian_warm_resident.so")
        sources.extend([warm_library, Path(__file__).with_name("cartesian_warm.cuh")])
        if against_strict:
            sources.append(LIBRARY.with_name("libcartesian_warm.so"))
    if case == "sandwich-cartesian-direct-matched":
        sources.append(LIBRARY.with_name("libcartesian_direct.so"))
    if diagnose_cartesian:
        sources.extend([LIBRARY.parent / "libscalar_simplex_timing.so", Path(__file__).with_name("recovery_timing.py")])
    if case in ("sandwich-cartesian-timing", "sandwich-cartesian-matched", "sandwich-cartesian-direct-matched", "sandwich-cartesian-warm-matched", "sandwich-cartesian-warm-impact", "sandwich-cartesian-warm-scalar"):
        sources.append(Path(__file__).with_name("recovery_timing.py"))
        sources.extend([Path(__file__).with_name("point_support.py"), LIBRARY.parent / "box_support.so"])
    if case in force_modes:
        force_dir = sc.ROOT / "build/checks/trial-force"
        sources.extend([Path(__file__).with_name("trial_force.py"), force_dir / "trial_force.so"])
    if point_window is not None:
        if case != "sandwich-tight-tangent":
            raise ValueError("Point interventions use the same tight search for every comparison")
        sources.extend(Path(__file__).with_name(name) for name in ("point_cause.py", "impact_system.py"))
    if tight:
        sources.extend([Path(__file__).with_name("point_support.py"), support_dir / (support_library + ".so")])
    admission = case.startswith(
        ("sandwich-admission", "sandwich-crossing", "sandwich-witness")
    )
    witness = case.startswith("sandwich-witness")
    crossing = witness or case.startswith("sandwich-crossing")
    library_dir = sc.ROOT / (
        "build/checks/trial-witness" if witness else "build/checks/trial-admission"
    )
    if admission:
        sources.extend(
            [
                Path(__file__).with_name("trial_admission.py"),
                library_dir
                / ("trial_crossing.so" if crossing else "trial_admission.so"),
            ]
        )
        if crossing:
            sources.append(
                Path(__file__).with_name(
                    "trial_witness.patch" if witness else "trial_contact_input.patch"
                )
            )
    if case.endswith("-residual"):
        sources.append(Path(__file__).with_name("impact_residual.py"))
    if recovery_case or "timing" in case or "profile" in case:
        sources.extend(
            Path(__file__).with_name(name)
            for name in (
                "accepted_tangent.py",
                "recovery_vertex.py",
                "recovery_timing.py",
                "recovery_audit.py",
            )
        )
    capture_system = case in ("sandwich-system", "sandwich-no-95-y", "sandwich-stiffness")
    trace_slip = case in (
        "sandwich-slip",
        "sandwich-clear-pair-tangent",
        "sandwich-anchor-history18",
        "sandwich-accepted-slip18",
    )
    if capture_system or trace_slip or case == "sandwich-probe-tangent":
        sources.extend(
            [
                Path(__file__).with_name("impact_system.py"),
                Path(__file__).parents[1] / "run_bulk_inverse.py",
            ]
        )
    with sc.ExperimentRecord(out, sources) as record:
        model.save(out / "model.npz")
        record.case(case, sim, out / "model.npz")
        dat = sim.solvers[0].dat
        native_refine = dat._refine
        lp = None
        if g1:
            lp = sc.bind_g1(sim, model, meta, None)
        elif cartesian:
            control_library = LIBRARY.with_name("libcartesian_warm.so") if against_strict else LIBRARY
            if warm_resident:
                control_library = LIBRARY.with_name("libcartesian_warm_rebase.so")
            lp = CartesianPoints(sim.solvers[0], model, warm_library if case.endswith("warm-scalar") else control_library)
            dat._refine = lp.refine
        elif case != "sandwich-native-dat":
            lp = sc.bind_sandwich(sim, model, None)
        shared_refine = dat._refine
        if case == "sandwich-native-then-shared":
            dat._refine = native_refine
        s = sim.solvers[0]
        if case in force_modes:
            from trial_force import install as install_force
            assert not model.analytic_collision
            native_dual = s.dual_calls
            install_force(s, force_modes[case], force_dir)
        if tangent_search:
            from vertex_lab.model.data import TransitionPhase
            from point_support import bind_coverage
            if not cartesian:
                bind_coverage(s, model)
            if (tight and not cartesian) or case == "sandwich-retain-tangent":
                s.point_calls = dat.bind_point_motion(model)
                s.point_publish = s.transitions[TransitionPhase.ANCHOR_ACCEPT]
        if case == "sandwich-cartesian-shadow":
            import os
            original = CartesianPoints(s, model, Path(os.environ["VERTEX_XYZ_REFERENCE"]))
            dat._refine = original.refine
            sim.enable_graph()
            samples = []
            def shadow():
                lp.solve()
                original.solve()
                d = s.integration.displacement.numpy()[0,:lp.soft]
                a, b = original.alpha.numpy(), lp.alpha.numpy()
                diff = (a[:3*lp.soft]-b[:3*lp.soft]).reshape(-1,3)*d
                old_stats = original.simplex.stats.numpy()
                samples.append([frame, outer, float(np.abs(diff).max()), float(np.max(abs(a[-2:]-b[-2:]))),
                                float(np.dot(a.astype(float)-b, lp.weight.numpy())), old_stats.tolist()])
                if np.abs(diff).max()>1e-8 or frame==11:
                    np.savez_compressed(out / f"shadow-{frame}-{outer}.npz", old=a, new=b, delta=d,
                                        caps=lp.box.numpy(),weight=lp.weight.numpy())
                original.publish()
            dat._refine=shadow
            for frame in range(1,14):
                if frame<10:
                    sim.graph.replay()
                else:
                    outer=-1
                    def counted():
                        nonlocal outer
                        outer+=1
                        shadow()
                    dat._refine=counted
                    sim._advance()
            (out/"shadow.json").write_text(json.dumps(samples))
            return
        if audit_support:
            from point_support import record_queue
            finish_support = record_queue(s, out)
        if audit_search:
            import csv
            pages = dat.search_data
            snapshots = []
            failures = []
            if search_capacity == 16384 and case != "sandwich-control":
                def watch_call(call, index, reset):
                    def observed():
                        call()
                        if not failures:
                            status = s.integration.status.numpy()[0].tolist()
                            if status[2]:
                                failures.append(dict(frame=current_frame, outer=outer, reset=bool(reset), stage=index, status=status, state=pages.State.numpy()[0].tolist(), counts_sum=int(pages.Counts.numpy().sum()), query=int(pages.query_sizes.numpy()[0]), control=pages.control.numpy()[0].tolist()))
                    return observed
                for reset, calls in dat.search.items():
                    dat.search[reset] = tuple(watch_call(call, i, reset) for i, call in enumerate(calls))
            orig_refine = dat._refine
            def collect_search():
                state = pages.State.numpy()[0]
                sizes = pages.Sizes.numpy()[0]
                status = s.integration.status.numpy()[0]
                snapshots.append((current_frame, outer, int(state[2]), int(sizes[0]), int(sizes[1]), int(status[0]), int(pages.query_sizes.numpy()[0]), int(status[2])))
                orig_refine()
            dat._refine = collect_search
        if case in (
            "sandwich-recovery-timing",
            "sandwich-bound-timing",
            "sandwich-recovery-profile",
            "sandwich-bound-profile",
        ):
            from recovery_timing import compare

            compare(
                sim,
                model,
                lp,
                out,
                6 if case in ("sandwich-bound-timing", "sandwich-bound-profile") else 4,
                profile=case in ("sandwich-recovery-profile", "sandwich-bound-profile"),
            )
            return
        if case == "sandwich-cartesian-timing":
            from recovery_timing import compare_cartesian
            compare_cartesian(sim, lp, out, record)
            return
        if case in ("sandwich-cartesian-matched", "sandwich-cartesian-direct-matched", "sandwich-cartesian-warm-matched", "sandwich-cartesian-warm-impact", "sandwich-cartesian-warm-scalar"):
            from recovery_timing import matched_cartesian
            direct = CartesianPoints(s, model, LIBRARY.with_name("libcartesian_direct.so")) if case.endswith("direct-matched") else None
            if case.endswith("warm-impact"):
                from recovery_timing import check_point_warm
                check_point_warm(sim, lp, CartesianPoints(s, model, warm_library), out)
                return
            if case.endswith("warm-matched"):
                direct = CartesianPoints(s, model, warm_library)
            if warm_live:
                from recovery_timing import compare
                compare(sim, model, lp, out, setup=lambda solver: setattr(solver.dat, "_refine", direct.refine), trials=3)
            else:
                matched_cartesian(sim, model, lp, out, direct, repeat_impact=warm_resident)
            return
        if diagnose_cartesian:
            from recovery_timing import diagnose_cartesian
            diagnose_cartesian(sim, lp, model, out, case.endswith("-profile"))
            return
        if replay_cartesian:
            comparison = CartesianPoints(s, model)
            scalar_refine = dat._refine
            def matched():
                scalar_refine()
                if current_frame == 12 and outer > 0:
                    comparison.solve()
                    comparison.audit(s, out, outer)
            dat._refine = matched
        search = s.linesearch
        if admission:
            from trial_admission import install as bind_admission

            def setup(solver):
                original = solver.refresh_calls
                lib = bind_admission(solver, library_dir, crossing=crossing)
                if case.startswith("sandwich-witness-prediction"):
                    solver.refresh_calls = (original[0], solver.refresh_calls[1])
                return lib

            if case.endswith("-timing"):
                from recovery_timing import compare

                compare(sim, model, lp, out, setup=setup)
                return
            old_refresh = s.refresh_calls
            setup(s)
            if case.endswith("-once-residual"):
                new_refresh = s.refresh_calls
                refresh = s.refresh_outer

                def one_refresh(first):
                    s.refresh_calls = (
                        new_refresh if first and current_frame == 12 else old_refresh
                    )
                    refresh(first)

                s.refresh_outer = one_refresh
        if recovery_case:
            from accepted_tangent import install

            install(
                s,
                model,
                recovery_modes[case],
                sc.ROOT / "build/checks/mesh-accepted-tangent",
            )
        w = sim.worlds[0]
        trace = []
        contact_rows = []
        forces = []
        joint_values = []
        q = [w.body_pose.numpy().copy() if g1 else w.positions().copy()]
        if g1:
            j = s.joint_acceptance
            publish = j.call_publish

            def observe():
                a = j.rigid.anchor.numpy()[0, :, 2]
                t = j.rigid.trial.numpy()[0, :, 2]
                publish()
                trace.append(np.stack([a, t, j.rigid.anchor.numpy()[0, :, 2]]))

            j.call_publish = observe
        elif case in (
            "sandwich-control",
            "sandwich-cartesian-replay",
            "sandwich-retain-tangent",
            "sandwich-tight-tangent",
            "sandwich-diameter-tangent",
            "sandwich-tangent-coverage",
            "sandwich-clear-history",
            "sandwich-inner40",
            "sandwich-impact",
            "sandwich-system",
            "sandwich-stiffness",
            "sandwich-probe-tangent",
            "sandwich-no-95-y",
            "sandwich-slip",
            "sandwich-clear-pair-tangent",
            "sandwich-anchor-history18",
            "sandwich-accepted-slip18",
        ):
            refine = s.dat._refine

            def observe_cloth():
                refine()
                if 10 <= current_frame <= 14:
                    dx = s.integration.displacement.numpy()[
                        0, : model.soft_vertex_count, 2
                    ]
                    alpha = s.dat.iteration.Next.numpy()[0, : model.soft_vertex_count]
                    trace.append(np.stack((dx, alpha)))

            s.dat._refine = observe_cloth
            if trace_slip and case != "sandwich-slip":
                assemble = s.assemble_outer

                def assemble_without_tangent(first):
                    if (
                        case in ("sandwich-anchor-history18", "sandwich-accepted-slip18")
                        and current_frame == 12
                        and outer == 18
                    ):
                        from impact_system import replay_contact_history

                        increment = case == "sandwich-accepted-slip18"
                        replay_contact_history(s, sc.gpu, contact_rows, [95, 125, 127, 128], accepted_increment=increment)
                        if increment:
                            replay_contact_history(s, sc.gpu, contact_rows, [95, 131, 132, -1], accepted_increment=True)
                    if (
                        case == "sandwich-clear-pair-tangent"
                        and current_frame == 12
                        and outer == 19
                    ):
                        from impact_system import clear_pair_tangent

                        clear_pair_tangent(s, sc.gpu)
                    assemble(first)

                s.assemble_outer = assemble_without_tangent
            if case == "sandwich-probe-tangent":
                advance = dat.advance

                def record_tangent(reset):
                    advance(reset)
                    if current_frame == 12 and not reset:
                        from impact_system import probe_tangent

                        probe_tangent(dat, model, out, current_frame, outer)

                dat.advance = record_tangent
            original_solve = s.pcg.solve

            def solve():
                nonlocal outer
                outer += 1
                intervene = current_frame == 12 and outer == 20
                if trace_slip and 10 <= current_frame <= 13:
                    from impact_system import capture_contact_rows

                    contact_rows.extend(capture_contact_rows(s, current_frame, outer))
                if intervene and case == "sandwich-clear-history":
                    s.pcg.history.zero_()
                if intervene and case == "sandwich-inner40":
                    s.pcg.inner = 40
                    s.pcg._submit_solve = None
                if intervene and case == "sandwich-impact":
                    h = s.contact.history
                    count = int(h.control.numpy()[0, 0])
                    slots = h.rows.numpy()[0, :count]
                    ids = h.ids.numpy()[0, :, slots]
                    weight = h.weights.numpy()[0, :, slots]
                    include = np.any((ids == 117) & (abs(weight) > 1e-6), axis=1)
                    np.savez(
                        out / "last-outer.npz",
                        trial=s.integration.trial.numpy(),
                        anchor=s.integration.anchor.numpy(),
                        rhs=s.assembly.data.rhs.numpy(),
                        ids=ids[include],
                        weights=weight[include],
                        state=h.state.numpy()[0, slots[include]],
                        count=count,
                    )
                first_system = case in ("sandwich-system", "sandwich-stiffness") and current_frame == 12 and outer == 1
                system_out = out / "first-outer" if first_system else out
                if first_system:
                    system_out.mkdir()
                if capture_system and (intervene or first_system):
                    from impact_system import capture

                    capture(s, system_out)
                    if case == "sandwich-stiffness":
                        from impact_system import capture_bulk_stiffness
                        capture_bulk_stiffness(s, system_out)
                    if case == "sandwich-no-95-y":
                        s.assembly.data.rhs[95 * 3 + 1 : 95 * 3 + 2].zero_()
                original_solve()
                if capture_system and (intervene or first_system):
                    np.savez(
                        system_out / "direction.npz",
                        rhs=s.assembly.data.rhs.numpy(),
                        solution=s.assembly.data.solution.numpy(),
                        residual=s.assembly.data.residual.numpy(),
                        soft=s.pcg.soft_result.numpy(),
                    )

                if intervene and case == "sandwich-inner40":
                    s.pcg.inner = 10
                    s.pcg._submit_solve = None

            s.pcg.solve = solve
        elif case.endswith("-residual"):
            from impact_residual import attach

            attach(s, out, search, lambda: current_frame)
            if case == "sandwich-frame-history-residual":
                from impact_residual import trace_frame_history
                trace_frame_history(s, out, lambda: current_frame)
        elif case == "sandwich-bound-audit":
            from recovery_audit import observe

            finish_audit = observe(s, out)
        else:
            sim.enable_graph()
        if point_window is not None:
            from point_cause import observe
            finish_point = observe(s, sc.gpu, out, point_window, point_vertices, lambda: (current_frame, outer), point_rhs95)
        if frames is None:
            frames = (
                14 if capture_system or case == "sandwich-impact" else round(2 / dt)
            )
        error = None
        for frame in range(1, frames + 1):
            outer = 0
            current_frame = frame
            if frame == 101 and hold_load is not None:
                if hold_native:
                    s.dual_calls = native_dual
                load = w.body_force.numpy()
                load[1, 1] += hold_load
                w.body_force.copy_(sc.gpu.tensor(load))
            if frame == 11 and case in (
                "sandwich-native-then-shared",
                "sandwich-shared-then-native",
            ):
                dat._refine = (
                    shared_refine
                    if case == "sandwich-native-then-shared"
                    else native_refine
                )
                sim.enable_graph()
            if case == "g1-no-ground-response" and frame == 12:
                plane = s.plane.plane_input.numpy()
                plane[:, :, 3] -= 2
                s.plane.plane_input.copy_(sc.gpu.tensor(plane))
                s.plane.call_plane_table()
            if case == "sandwich-lift-upper" and frame in (101, 121):
                loads = w.body_force.numpy()
                loads[1, 2] = model.bodies[1].mass * (10.31 if frame == 101 else 9.81)
                w.body_force.copy_(sc.gpu.tensor(loads))
            if (
                case in ("sandwich-release-friction", "sandwich-lower-friction")
                and frame == 101
            ):
                values = s.integration.settings.numpy()
                assert np.isclose(values[0, 2], 1.5)
                values[0, 2] = 0.15 if case == "sandwich-lower-friction" else 0.0
                s.integration.settings.copy_(sc.gpu.tensor(values))
            try:
                sim.step()
            except RuntimeError as exc:
                error = str(exc)
                if tangent_search:
                    print("failed frame/outer", frame, outer, s.integration.status.numpy(), s.assembly.data.diagnostic.numpy(), flush=True)
                break
            q.append(w.body_pose.numpy().copy() if g1 else w.positions().copy())
            if g1:
                joint_values.append(w.joint_state.numpy().copy())
                active = s.plane.data.active.numpy()[0, :, 0] != 0
                reaction = s.plane.data.recovered.numpy()[0, :, 2, 0]
                owner = model.data.vertex_body
                forces.append(
                    [
                        reaction[(owner == b) & active].sum()
                        for b in range(len(model.bodies))
                    ]
                )
        if point_window is not None:
            finish_point()
        if audit_support:
            finish_support()
        if audit_search:
            with (out / "search-counts.csv").open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(("frame","outer","cached","queue0","queue1","dat_candidates","query_last","status"))
                writer.writerows(snapshots)
            (out / "search-errors.json").write_text(json.dumps(failures, indent=2))
        if case == "sandwich-bound-audit":
            finish_audit()
        if trace_slip:
            (out / "contact-rows.json").write_text(json.dumps(contact_rows))
        np.savez_compressed(
            out / "record.npz", q=q, stages=trace, plane_z=forces, joint=joint_values
        )
        info = dict(
            completed=len(q) - 1,
            dt=dt,
            error=error,
            simplex=lp.simplex.stats.numpy().tolist() if lp else None,
        )
        (out / "status.json").write_text(json.dumps(info, indent=2))
        print(case, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "case",
        choices=[
            "sandwich-cartesian",
            "sandwich-cartesian-shadow",
            "sandwich-cartesian-matched",
            "sandwich-cartesian-direct-matched",
            "sandwich-cartesian-warm-matched",
            "sandwich-cartesian-warm-impact",
            "sandwich-cartesian-warm-scalar",
            "sandwich-cartesian-timing",
            "sandwich-cartesian-cause",
            "sandwich-cartesian-cause-profile",
            "sandwich-cartesian-replay",
            "g1-control",
            "g1-no-ground-response",
            "g1-half-step",
            "sandwich-native-dat",
            "sandwich-native-then-shared",
            "sandwich-shared-then-native",
            "sandwich-no-friction",
            "sandwich-release-friction",
            "sandwich-half-step",
            "sandwich-clear-history",
            "sandwich-inner40",
            "sandwich-impact",
            "sandwich-system",
            "sandwich-stiffness",
            "sandwich-probe-tangent",
            "sandwich-no-95-y",
            "sandwich-slip",
            "sandwich-clear-pair-tangent",
            "sandwich-anchor-history18",
            "sandwich-accepted-slip18",
            "sandwich-control",
            "sandwich-retain-tangent",
            "sandwich-tight-tangent",
            "sandwich-diameter-tangent",
            "sandwich-tangent-coverage",
            "sandwich-recovery-timing",
            "sandwich-bound-timing",
            "sandwich-bound-audit",
            "sandwich-recovery-profile",
            "sandwich-bound-profile",
            "sandwich-native-residual",
            "sandwich-frame-history-residual",
            "sandwich-force-control-residual",
            "sandwich-force-bulk-residual",
            "sandwich-force-stick-residual",
            "sandwich-admission",
            "sandwich-admission-once-residual",
            "sandwich-admission-timing",
            "sandwich-crossing",
            "sandwich-crossing-once-residual",
            "sandwich-crossing-timing",
            "sandwich-witness",
            "sandwich-witness-prediction",
            "sandwich-witness-prediction-timing",
            "sandwich-witness-once-residual",
            "sandwich-witness-residual",
            "sandwich-witness-timing",
            "sandwich-post-trial",
            "sandwich-commit-full",
            "sandwich-post-bound",
            "sandwich-low-friction",
            "sandwich-low-drop",
            "sandwich-lift-upper",
            "sandwich-lower-friction",
        ],
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--search-capacity", type=int)
    parser.add_argument("--audit-search", action="store_true")
    parser.add_argument("--audit-support", action="store_true")
    parser.add_argument("--point-window", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="Enable point projection for inclusive 100*frame+outer range; log impact")
    parser.add_argument("--point-vertices", type=int, nargs="+", help="Restrict projection to these cloth vertices")
    parser.add_argument("--point-rhs95", type=float, help="Replace only 95 y RHS at frame 12 outer 20 (N)")
    parser.add_argument("--hold-load", type=float, help="Apply a sustained y force (N) to the upper box from frame 101")
    parser.add_argument("--hold-native", action="store_true", help="Resume unmodified force updates from the same settled state")
    parser.add_argument("--drop-offset-mm", type=float, default=0., help="Change only the upper box starting height in the force study")
    parser.add_argument("--warm-rebase", action="store_true", help="Also test point bases that need a different rigid bound")
    parser.add_argument("--warm-live", action="store_true", help="Time normal frame graphs with each solver publishing its own result")
    parser.add_argument("--against-strict", action="store_true", help="Use the previous zero-corner warm solver as the control")
    parser.add_argument("--warm-resident", action="store_true", help="Use the higher-residency global solver")
    args = parser.parse_args()
    if args.warm_resident and args.against_strict:
        parser.error("--warm-resident uses the four-corner solver as its control")
    if args.warm_resident:
        args.warm_rebase = True
    if args.against_strict and not (args.warm_rebase and args.case == "sandwich-cartesian-warm-matched"):
        parser.error("--against-strict requires --warm-rebase and sandwich-cartesian-warm-matched")
    if args.warm_live and args.case != "sandwich-cartesian-warm-matched":
        parser.error("--warm-live requires sandwich-cartesian-warm-matched")
    if args.warm_rebase and not args.case.startswith("sandwich-cartesian-warm"):
        parser.error("--warm-rebase requires a point warm-start comparison")
    if args.drop_offset_mm and not args.case.startswith("sandwich-force-"):
        parser.error("--drop-offset-mm applies to the sandwich force study")
    if args.hold_native and args.hold_load is None:
        parser.error("--hold-native requires --hold-load")
    if args.hold_load is not None and args.case != "sandwich-force-bulk-residual":
        parser.error("The matched holding comparison starts from the bulk correction trajectory")
    if (args.point_vertices is not None or args.point_rhs95 is not None) and args.point_window is None:
        parser.error("point vertex and RHS interventions need --point-window")
    run(args.case, args.output, args.frames, args.search_capacity, args.audit_search, args.audit_support, args.point_window, args.point_vertices, args.point_rhs95, args.hold_load, args.hold_native, args.drop_offset_mm, args.warm_rebase, args.warm_live, args.against_strict, args.warm_resident)
