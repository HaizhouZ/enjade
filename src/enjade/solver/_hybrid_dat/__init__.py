"""Internal single-world hybrid DAT implementation."""


import numpy as np

from .rows import joint_tables


def model_metadata(model):
    return dict(bodies=[dict(mass=b.mass, inertia=b.inertia) for b in model.bodies],
                joints=[j.to_dict() for j in model.joints])


def bind_local_jacobi(j, model, *, terminal=False):
    import cutlass
    from enjade.aot.dispatch import programs
    from enjade.common import runtime as gpu

    desc, frames, _ = joint_tables(model_metadata(model))
    j.local_desc = gpu.tensor(np.asarray(desc, dtype=np.int32).reshape(-1))
    j.local_frames = gpu.tensor(np.asarray(frames, dtype=np.float64))
    kernel = programs().solver._hybrid_dat.local_jacobi.append_scalar
    mode = (1 if j.candidate_rows else 2) if terminal else 0
    sizes = tuple(map(cutlass.Int32, (len(desc), j.row_shape[-1], mode)))
    desc_view, frames_view, columns = (
        t.cute_flat for t in (j.local_desc, j.local_frames, j._body_columns)
    )

    def bind_world(w):
        def flat(t):
            return t[w:w + 1].cute_flat

        return gpu.BoundLaunch(
            kernel, flat(j.rigid.anchor), flat(j.rigid.trial), desc_view, j.Local[w].as_cute(1),
            flat(j.Scale), flat(j.Budget), frames_view, columns, j.Raw[w].as_cute(1),
            *map(flat, (j.Bound, j.Soft, j.SoftId, j.Rows, j.integration.status)), *sizes,
        )

    launches = tuple(map(bind_world, range(j.row_shape[0])))

    def solve():
        for append in launches:
            append()
        type(j).solve(j)

    j.solve = solve
    return launches


def bind(solver, model, coordinates, record_stats, *, jacobi_sweeps=0, final_ubt=False, joint_solver="maximal_jacobi", scalar_final=False, cloth_final_lp="scalar", motion_bounds=False):
    if model.analytic_collision or (solver.joint_acceptance is not None and solver.joint_acceptance.candidate_rows):
        if solver.joint_acceptance is None:
            raise ValueError("Analytic Hybrid DAT requires Joint DAT")
        if solver.joint_acceptance.candidate_rows and cloth_final_lp != "scalar":
            raise ValueError("Mixed Hybrid DAT requires scalar point fractions")
        if joint_solver == "primal_simplex_jacobi":
            raise ValueError("Primal joint baseline requires mesh contacts")
        if coordinates != "unit" or final_ubt or jacobi_sweeps:
            raise ValueError("Analytic Hybrid DAT supports unit weights and dat_max_passes")
        return _bind_analytic(solver, model, joint_solver, scalar_final, record_stats, motion_bounds)
    if motion_bounds:
        raise ValueError("Primitive motion bounds require analytic collisions")
    if scalar_final:
        raise ValueError("Scalar final LP requires analytic contacts")
    if model.soft_vertex_count and (not solver.point_publish or (solver.joint_acceptance is not None and not solver.point_calls)):
        raise ValueError("Hybrid DAT requires point projection")
    metadata = model_metadata(model)
    j = solver.joint_acceptance
    if jacobi_sweeps:
        if j is None:
            raise ValueError("Joint Jacobi sweeps require an articulated model")
        if jacobi_sweeps > j.rounds:
            raise ValueError("Jacobi sweeps exceed the configured DAT budget")
        j.rounds = jacobi_sweeps
    from enjade.contact.dat_joint import bind_program
    from .bounded_admission import Admission, direct_passes
    from .spatial import bind_final_dual

    dual = bind_final_dual(solver, model, metadata, bind_program, cloth_final_lp=cloth_final_lp,
                           ratio_probe=3 if coordinates == "unit" else 0,
                           final_ubt=final_ubt)

    width = _bind_intermediate(solver, model, joint_solver) if j is not None else 0
    method = "maximal joint Jacobi with pair UBT" if joint_solver == "maximal_jacobi" else "joint primal simplex"

    dat = solver.dat
    if record_stats:
        solver.dat_counters = (*dual.admission.counters, dual.row_count)
        if dual.selected_count is not dual.row_count:
            solver.dat_counters += (dual.selected_count,)

    def report():
        result = dict(cloth_final_lp=cloth_final_lp, joint_columns=width,
                      hybrid_joint_solver=joint_solver, dat_solver=f"{method} + point DAT, final spatial dual",
                      final_simplex_backend="cute",
                      intermediate_inequality_elimination=joint_solver == "maximal_jacobi", lp_coordinates=coordinates,
                      lp_objective="displacement", final_dual_scheduler=True,
                      hybrid_dat_backend="cute", intermediate_block_jacobi_sweeps=j.rounds if j is not None else dat.refinement_rounds + 1,
                      local_upper_bound_pass=joint_solver != "primal_simplex_jacobi",
                      explicit_final_upper_bound_pass=final_ubt)
        if j is None:
            result.update(dat_solver="point DAT, final spatial dual", hybrid_joint_solver=None,
                          intermediate_inequality_elimination=False, local_upper_bound_pass=False)
        if dual.rod is not None:
            result.update(section_projection=True, grid_preclip=dual.preclip is not None)
        if model.mpm is not None:
            result["dat_solver"] = "local grid DAT, final spatial dual"
        if record_stats:
            result["final_direct_passes"] = direct_passes(dual.admission)
            result["final_dual"] = dual.admission.stats.numpy().tolist()
            state = dual.admission.admission_state.numpy()
            result["final_route"] = Admission(int(state[0])).name
            result["final_rows"] = int(dual.row_count.numpy()[0])
            result["selected_endpoints"] = int(dual.selected_count.numpy()[0])
        return result
    return report

def _bind_intermediate(solver, model, mode):
    from copy import copy

    local = solver.joint_acceptance = copy(solver.joint_acceptance)
    width = local.row_shape[1]
    if width > (31 if mode == "primal_simplex_jacobi" else 64):
        raise ValueError("Joint block exceeds the local solver capacity")
    local.schedule_propagation(local.rounds, primal=mode == "primal_simplex_jacobi")
    bind_local_jacobi(local, model)
    return width


def _bind_analytic(solver, model, joint_solver, scalar_final, record_stats, motion_bounds):
    """Reuse the primitive and joint inequalities for the last coupled solve."""
    from copy import copy
    from enjade.common import runtime as gpu
    import cutlass
    from enjade.contact.dat_joint import bind_program, pack_scalar_rows
    from enjade.contact.dat_rows import bind_admission
    from .bounded_admission import direct_passes

    j = solver.joint_acceptance
    worlds, n, capacity = j.row_shape
    if worlds != 1:
        raise ValueError("Analytic Hybrid DAT requires one world per solver")
    # Full-shape support rows bound a common motion fraction per body.
    # Preserve this parameterization in the coupled final Joint DAT LP.
    if (not j.candidate_rows and not j.round_pairs and not scalar_final and len(model.planes) == 1 and np.array_equal(model.planes[0], [0, 0, 1, 0])
            and all(b.mode == "dynamic" for b in model.bodies)
            and all(edge.parent >= 0 for edge in model.joints)):
        from .analytic import bind_spatial
        report = bind_spatial(solver, model, record_stats, motion_bounds=motion_bounds)
        width = _bind_intermediate(solver, model, joint_solver)
        return lambda: dict(report(), hybrid_joint_solver=joint_solver, joint_columns=width)
    if motion_bounds and not j.round_pairs:
        raise ValueError("Primitive motion bounds require floating bodies on a horizontal ground plane")
    append, = bind_local_jacobi(j, model, terminal=True)
    ns = j.soft_count
    sparse = j.candidate_rows and capacity >= 1 << 18
    owners = gpu.empty(2 * capacity, dtype="int32", sparse=sparse)
    values = gpu.empty(14 * capacity, dtype="float64", sparse=sparse)
    rhs = gpu.empty(capacity, dtype="float64", sparse=sparse)
    # Each LP row references two seven-wide spans. Pad short vectors with
    # zero upper bounds and zero objective weights, never extra motion.
    padded = max(7, n + ns)
    source = gpu.zeros(2 * padded + 9)
    source[:n + ns].fill_(1.)
    source[padded + 9:padded + 9 + n + ns].fill_(1.)
    unit = j.JointPrevious.view(-1) if n == padded else gpu.zeros(padded)
    blocks = j.launch_budget.workers(capacity)
    # Joint-only rows carry a stable key to preserve pivot ties.
    pack = bind_program(pack_scalar_rows, j.Soft if j.candidate_rows else j.Local,
                        j.Bound if j.candidate_rows else j.Budget, j.Rows, owners, values, rhs,
                        cutlass.Int32(0 if j.candidate_rows else n), j.SoftId, j.Soft.view("int32"), blocks=blocks)
    device, solve = bind_admission(owners, values, rhs, j.Rows, source, unit,
                                   j.integration.status, 8e-7, bind_program, budget=j.launch_budget,
                                   ordered_rigid=not j.candidate_rows)
    final = copy(solver)
    if not model.analytic_collision and solver.dat.search_builder is not None:
        from .spatial import terminal_search
        final.dat = terminal_search(solver.dat)
    final.joint_acceptance = copy(j)
    final.joint_acceptance.terminal = True

    section = None
    if model.rod_sections is not None:
        from ..rod import SectionMotion

        section = SectionMotion(j.launch_budget, model.rod_sections, j.integration,
                                j.iteration.Caps, j.Rows, j.SoftId, j.Soft, source, unit, prefix=n)
        if final.dat is solver.dat:
            final.dat = copy(solver.dat)
        final.dat.initializers = (section.project, *final.dat.initializers)
        final.point_calls = ()
        solver.section_accept = final.accept

    def coupled():
        append()
        if section is not None:
            section.caps()
            section.merge()
        pack()
        if ns:
            source[n:n + ns].copy_(j.iteration.Caps[0, :ns])
        solve()
        if section is not None:
            section.scatter()
        if ns:
            j.integration.factors[0, :ns].copy_(unit[n:n + ns])
        if 0 < n < unit.numel():
            j.JointPrevious.view(-1).copy_(unit[:n])

    if record_stats:
        solver.dat_counters = (*device.counters, j.Rows)
    final.joint_acceptance.solve = coupled
    solver.final_accept = final.accept
    width = _bind_intermediate(solver, model, joint_solver)

    def report():
        result = dict(hybrid_joint_solver=joint_solver, joint_columns=width,
                      intermediate_block_jacobi_sweeps=j.rounds, lp_coordinates="unit",
                      final_columns=n + ns)
        if j.candidate_rows:
            result["final_motion"] = "body_and_point_fraction" if ns else "body_fraction"
        if j.round_pairs:
            result["primitive_pair_rows"] = True
            result["final_motion"] = "body_fraction"
        if record_stats:
            result.update(final_rows=int(j.Rows.numpy()[0]), final_dual=device.stats.numpy().tolist(),
                          final_direct_passes=direct_passes(device))
        return result
    return report
