"""Interleave complete GPU graphs from identical saved allocations."""

import json

import numpy as np
from cuda.bindings import runtime as cuda

import shared_scenes as sc
from accepted_tangent import install
from prediction_time import checked


def device_buffers(roots):
    todo, seen, buffers = list(roots), set(), {}
    while todo:
        obj = todo.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, sc.gpu.Tensor):
            a = obj._allocation
            if a.device.kind == "cuda" and a.nbytes:
                buffers[a.address] = sc.gpu.Tensor(a, (a.nbytes,), np.uint8)
        elif isinstance(obj, dict):
            todo.extend(obj.values())
        elif isinstance(obj, (tuple, list)):
            todo.extend(obj)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(
            "vertex_lab."
        ):
            todo.extend(vars(obj).values())
    return list(buffers.values())


class Saved:
    def __init__(self, buffers):
        self.pairs = [(v, sc.gpu.empty(v.shape, dtype=v.dtype)) for v in buffers]
        self.save()

    def save(self):
        for v, copy in self.pairs:
            copy.copy_(v)

    def restore(self):
        for v, copy in self.pairs:
            v.copy_(copy)


def compare(sim, model, lp, out, policy=None, profile=False, setup=None, trials=12):
    gpu = sc.gpu
    solver = sim.solvers[0]
    gpu.current_stream().synchronize()
    graphs = [gpu.Graph(), gpu.Graph()]
    with graphs[0].capture():
        sim._advance()
    if setup is None:
        install(solver, model, policy, sc.ROOT / "build/checks/mesh-accepted-tangent")
    else:
        setup(solver)
    with graphs[1].capture():
        sim._advance()
    buffers = device_buffers([sim, vars(lp), vars(lp.simplex)])
    initial = Saved(buffers)
    stream = gpu.current_stream().cuda_stream
    begin, end = [checked(cuda.cudaEventCreate()) for _ in range(2)]

    def sample(index, count):
        checked(cuda.cudaEventRecord(begin, stream))
        for _ in range(count):
            graphs[index].replay()
        checked(cuda.cudaEventRecord(end, stream))
        checked(cuda.cudaEventSynchronize(end))
        assert solver.integration.status.numpy()[0, 2] == 0
        return float(checked(cuda.cudaEventElapsedTime(begin, end))) / count

    if profile:
        # Four frames on each scenario’s own settled trajectory, in separate capture windows.
        for k in (0, 1):
            initial.restore()
            sample(k, 96)
            checked(cuda.cudaProfilerStart())
            sample(k, 4)
            checked(cuda.cudaProfilerStop())
        return
    expected = []
    for graph in graphs:
        initial.restore()
        positions = [sim.worlds[0].positions().copy()]
        for _ in range(200):
            graph.replay()
            positions.append(sim.worlds[0].positions().copy())
        assert solver.integration.status.numpy()[0, 2] == 0
        expected.append(np.stack(positions))
    np.savez_compressed(
        out / "timing-trajectories.npz", native=expected[0], candidate=expected[1]
    )
    runs = []
    for k in [0, 1] + [0, 1, 1, 0] * trials:
        initial.restore()
        t = sample(k, 200)
        np.testing.assert_array_equal(sim.worlds[0].positions(), expected[k][-1])
        runs.append((k, t))
    initial.restore()
    start = Saved(buffers)
    frames = {}
    for f in range(1, 201):
        if f in (1, 11, 12, 13, 20, 40, 100, 200):
            start.save()
            pairs = []
            for k in [0, 1, 1, 0] * 6:
                start.restore()
                t = sample(k, 1)
                if k == 0:
                    np.testing.assert_array_equal(
                        sim.worlds[0].positions(), expected[0][f]
                    )
                pairs.append((k, t))
            start.restore()
            frames[f] = pairs
        graphs[0].replay()
    np.testing.assert_array_equal(sim.worlds[0].positions(), expected[0][-1])
    for e in (begin, end):
        checked(cuda.cudaEventDestroy(e))
    result = dict(warmup=runs[:2], trajectory=runs[2:], same_input=frames)
    (out / "timing.json").write_text(json.dumps(result, indent=2))
    print(
        "full frame medians",
        [np.median([t for i, t in runs[2:] if i == k]) for k in (0, 1)],
    )


def compare_cartesian(sim, scalar, out, record):
    """Compare full trajectories and both GPU simplex kernels on immutable scalar inputs."""
    from cartesian_points import CartesianPoints, LIBRARY
    from point_support import search_kernels

    model = sc.fr.Model.load(sc.SANDWICH)
    with search_kernels(LIBRARY.parent, "box_support"):
        other = sc.fr.Simulation(
            [model], dt=.01, sweeps=20, gravity=(0, 0, -9.81), cache_capacity=16384,
            solver_options=sc.fr.SolverSettings(inner=10, linesearch=True, joint_dat=False,
                                                dat_max_passes=8, affine_bodies=True))
    record.case("cartesian", other, out / "model.npz")
    spatial = CartesianPoints(other.solvers[0], model)
    other.solvers[0].dat._refine = spatial.refine
    sims = [sim, other]
    roots = out.parent
    expected = [np.load(roots / "native/record.npz")["q"],
                np.load(roots / "cartesian-final/trajectory.npz")["q"]]
    initial = []
    for scene, lp in zip(sims, (scalar, spatial)):
        scene.enable_graph()
        initial.append(Saved(device_buffers([scene, vars(lp), vars(lp.simplex)])))
    stream = sc.gpu.current_stream().cuda_stream
    events = [checked(cuda.cudaEventCreate()) for _ in range(201)]

    def mark(i):
        checked(cuda.cudaEventRecord(events[i], stream))

    def elapsed(i, j):
        return float(checked(cuda.cudaEventElapsedTime(events[i], events[j])))

    trajectories = []
    for run, k in enumerate([0, 1] + [0, 1, 1, 0] * 3):
        initial[k].restore()
        graph = sims[k].graph
        mark(0)
        for f in range(1, 201):
            graph.replay()
            mark(f)
        checked(cuda.cudaEventSynchronize(events[-1]))
        assert sims[k].solvers[0].integration.status.numpy()[0, 2] == 0
        endpoint = sims[k].worlds[0].positions()
        if k == 1 and run == 1:
            # Different optimal bases may round differently. Require the verified
            # cloth recovery, then compare every timed replay bit for bit.
            assert np.ptp(endpoint[:model.soft_vertex_count, 2]) < 1e-5
            expected[1][-1] = endpoint
        np.testing.assert_array_equal(endpoint, expected[k][-1])
        trajectories.append(dict(backend=k, warmup=run<2, ms=elapsed(0,200)/200,
                                 frames_ms=[elapsed(f-1,f) for f in range(1,201)]))
    (out / "frames.json").write_text(json.dumps(trajectories))
    print("Finished alternating full trajectories", flush=True)

    initial[0].restore()
    solver = sim.solvers[0]
    alternate = CartesianPoints(solver, sim.worlds[0].model)
    native = solver.dat._refine
    solvers = [scalar.simplex, alternate.simplex]
    graphs = [sc.gpu.Graph(), sc.gpu.Graph()]
    repeats = 8
    for graph, lp in zip(graphs, solvers):
        with graph.capture():
            for _ in range(repeats):
                lp.solve()
    frozen = []
    def matched():
        native()  # Publishes only scalar factors, and prepares its remapped row IDs.
        alternate.header()
        alternate.prepare()
        sample = dict(frame=f, outer=len(frozen)%21, candidates=int(solver.integration.status.numpy()[0,0]),
                      stats=[], us=[])
        for lp in solvers:
            lp.stats.zero_()
        for k in [0,1,1,0,0,1,1,0]:
            mark(0)
            graphs[k].replay()
            mark(1)
            checked(cuda.cudaEventSynchronize(events[1]))
            sample["us"].append([k, elapsed(0,1)*1000/repeats])
        for lp in solvers:
            stat = lp.stats.numpy().tolist()
            assert stat[0] == 0
            sample["stats"].append(stat[1:3])
        assert solver.integration.status.numpy()[0,2] == 0
        frozen.append(sample)

    solver.dat._refine = matched
    for f in range(1,201):
        if f in (1,11,12,13,20,100,200):
            sim._advance()
            np.testing.assert_array_equal(sim.worlds[0].positions(), expected[0][f])
        else:
            sim.graph.replay()
    assert len(frozen) == 147
    (out / "frozen.json").write_text(json.dumps(frozen))
    for event in events:
        checked(cuda.cudaEventDestroy(event))


def diagnose_cartesian(sim, scalar, model, out, profile):
    """Cross backend/variable/objective on identical live inputs; commit only the baseline."""
    from cartesian_points import CartesianPoints, LIBRARY
    from franka_shared_simplex import DeviceSimplex

    solver = sim.solvers[0]
    dat = solver.dat
    base = scalar.simplex
    ns = model.soft_vertex_count
    scratch = sc.gpu.empty_like(dat.iteration.Next)
    control = DeviceSimplex(LIBRARY.parent / "libscalar_simplex_timing.so", base.q,
                            4*int(dat.search_data.capacity), scalar.unused, scratch,
                            solver.integration.status, base.tolerance)
    spatial = CartesianPoints(solver, model)
    equal = CartesianPoints(solver, model)
    # One unit of total reward per soft point, divided equally among its three axes.
    equal.weight[:3*ns].fill_(1/3)
    equal.weight[3*ns:].fill_(1)
    solvers = [base, control, spatial.simplex, equal.simplex]
    names = ["adaptive_scalar", "serial_scalar", "serial_xyz", "serial_xyz_equal_weight"]
    sim.enable_graph()
    graphs = [sc.gpu.Graph() for _ in solvers]
    repeats = 6
    for graph, lp in zip(graphs, solvers):
        with graph.capture():
            for _ in range(repeats):
                lp.solve()
    begin, end = [checked(cuda.cudaEventCreate()) for _ in range(2)]
    stream = sc.gpu.current_stream().cuda_stream
    native = dat._refine
    samples = []
    def probe():
        nonlocal outer
        outer += 1
        native()
        if profile and (f,outer) not in ((12,1),(100,0)):
            return
        spatial.prepare()
        equal.box.copy_(spatial.box)
        for lp, graph in zip(solvers, graphs):
            lp.stats.zero_()
            graph.replay()
        baseline = dat.iteration.Next.numpy()[0]
        delta_obj = abs(float((scratch.numpy()[0].astype(float)-baseline).sum()))
        assert delta_obj < 1e-4, delta_obj
        caps = dat.iteration.Caps.numpy()[0]
        q = dict(frame=f, outer=outer, candidates=int(solver.integration.status.numpy()[0,0]),
                 scalar_objective_diff=delta_obj, backends={})
        for i, (name,lp) in enumerate(zip(names,solvers)):
            n,steps = map(int, lp.stats.numpy()[1:3])
            flat = lp.buffers[0]
            seed = 0
            if (i == 0 or i >= 2) and n:
                offset = lp.lib.seed_offset()//4
                seed = int(flat[offset:offset+2].numpy()[1])
            box = caps if i<2 else spatial.box.numpy()
            x = [baseline,scratch.numpy()[0],spatial.alpha.numpy(),equal.alpha.numpy()][i]
            q["backends"][name] = dict(columns=n,rows=int(lp.buffers[4].numpy()[0]),
                seed=seed,post_seed_steps=steps-seed if i>=2 else steps,
                total_pivots=steps if i>=2 else seed+steps,
                cut_columns=int((x < box-1e-6).sum()),us=[])
            if i==0 and n:
                offset = lp.lib.metric_offset()//4
                q["backends"][name]["post_seed_metrics"]=flat[offset:offset+4].numpy().tolist()
        if hasattr(spatial.simplex.lib, "cert_offset"):
            offset=spatial.simplex.lib.cert_offset()//4
            q["certificate"]=spatial.simplex.buffers[0][offset:offset+4].numpy().tolist()
        if hasattr(spatial.simplex.lib, "timer_offset") and q["backends"]["serial_xyz"]["columns"]:
            first=spatial.simplex.lib.timer_offset()//4
            buf=spatial.simplex.buffers[0]
            q["stage_us"]=(np.diff(buf[first:first+18].numpy().view(np.uint64)).astype(float)/1000).tolist()
            first=spatial.simplex.lib.seed_offset()//4
            q["basis_seed"]=buf[first:first+2].numpy().tolist()
        if (f,outer) in ((12,0),(12,1),(100,0)):
            header=dat.candidates.I.numpy()[0];k=q["candidates"];offset=header[sc.Field.dat_candidates]
            np.savez_compressed(out/f"input-{f}-{outer}.npz",
                pairs=header[offset:offset+5*k].reshape(-1,5), normal=dat.candidates.Geometry.numpy()[0,:k,:3],
                coeff=dat.candidates.Coefficients.numpy()[0,:k], delta=solver.integration.displacement.numpy()[0],
                caps=spatial.box.numpy(),weight=spatial.weight.numpy(),alpha=spatial.alpha.numpy(),
                owner=spatial.owner.numpy(), gamma=spatial.simplex.q.gamma)
            q["cartesian_initial_batch"] = initial_cartesian_batch(solver, spatial, q["candidates"])
        if profile:
            sc.gpu.current_stream().synchronize()
            checked(cuda.cudaProfilerStart())
            for graph in graphs:
                graph.replay()
            sc.gpu.current_stream().synchronize()
            checked(cuda.cudaProfilerStop())
        else:
            for i in [0,1,2,3,3,2,1,0]*2:
                checked(cuda.cudaEventRecord(begin,stream))
                graphs[i].replay()
                checked(cuda.cudaEventRecord(end,stream))
                checked(cuda.cudaEventSynchronize(end))
                q["backends"][names[i]]["us"].append(float(checked(cuda.cudaEventElapsedTime(begin,end)))*1000/repeats)
        assert solver.integration.status.numpy()[0,2]==0
        for lp in solvers:
            assert lp.stats.numpy()[0]==0
        samples.append(q)

    dat._refine = probe
    reference = np.load(out.parent/"native/record.npz")["q"]
    for f in range(1,101):
        if f in (12,100):
            outer = -1
            sim._advance()
            np.testing.assert_array_equal(sim.worlds[0].positions(), reference[f])
        else:
            sim.graph.replay()
    (out/"causes.json").write_text(json.dumps(samples,indent=2))
    for event in (begin,end):
        checked(cuda.cudaEventDestroy(event))


def initial_cartesian_batch(solver, spatial, candidates):
    """Construct a feasible simultaneous dual-simplex pivot batch at the box basis."""
    dat = solver.dat
    header = dat.candidates.I.numpy()[0]
    start = int(header[sc.Field.dat_candidates])
    pairs = header[start:start+5*candidates].reshape(-1,5)
    coeff = dat.candidates.Coefficients.numpy()[0,:candidates].astype(float)
    normal = dat.candidates.Geometry.numpy()[0,:candidates,:3].astype(float)
    delta = solver.integration.displacement.numpy()[0].astype(float)
    ns = spatial.soft
    owner = spatial.owner.numpy()
    caps, costs = spatial.box.numpy(), spatial.weight.numpy()
    reduced = spatial.simplex.buffers[1].numpy()[9:]
    ee = pairs[:,0] != 0
    e,h = np.where(ee[:,None] | (np.arange(4)<3))
    ids = np.zeros((len(e),6),int)
    val = np.zeros((len(e),6))
    for side,end in enumerate((np.where(ee[e],h//2,0),np.where(ee[e],2+h%2,1+h))):
        v = pairs[e,1+end]
        soft = v<ns
        for axis in range(3):
            k = 3*side+axis
            ids[soft,k] = 3*v[soft]+axis
            val[soft,k] = (2*side-1)*normal[e[soft],axis]*delta[v[soft],axis]
        ids[~soft,3*side] = 3*ns+owner[v[~soft]]
        val[~soft,3*side] = -coeff[e[~soft],4+end[~soft]]
    gain = (val*caps[ids]).sum(axis=1)-spatial.simplex.q.gamma*coeff[e,h]
    val[reduced[ids]<0] = 0.
    scale = np.max(np.abs(val),axis=1)
    priority = np.divide(gain,scale,out=np.zeros_like(gain),where=scale>0)
    eligible = np.flatnonzero(priority>1e-9)
    occupied = set()
    selected = []
    for r in eligible[np.argsort(-priority[eligible],kind="stable")]:
        active = val[r]!=0
        cols = ids[r,active]
        if len(set(cols))!=len(cols) or not occupied.isdisjoint(cols):
            continue
        positive = val[r]>0
        if not positive.any():
            continue
        pivots = ids[r,positive]
        entering = pivots[np.argmin(costs[pivots]/val[r,positive])]
        selected.append(int(entering))
        occupied.update(cols)
    axes = np.bincount([k%3 for k in selected if k<3*ns],minlength=3)
    return dict(violated_endpoint_rows=len(eligible), independent=len(selected),
                axes=axes.tolist(),bodies=sum(k>=3*ns for k in selected))


def matched_cartesian(sim, model, spatial, out, direct=None, repeat_impact=False):
    """Time both full graphs on identical states by replaying accepted fractions."""
    gpu = sc.gpu
    solver = sim.solvers[0]
    dat = solver.dat
    if direct is None:
        scalar = sc.bind_sandwich(sim, model, None, factors=gpu.empty_like(dat.iteration.Next))
        alternate_solve = dat._refine
    else:
        alternate_solve = direct.solve
    initial = Saved(device_buffers([sim]))
    per_frame = gpu.empty((21, spatial.alpha.shape[0]))
    trace = gpu.empty((200, *per_frame.shape))
    frames = [trace[i] for i in range(200)]

    stamps = gpu.empty((21, 2), dtype="int64")
    profiles = gpu.empty((2, 200, 21, 2), dtype="int64")

    def capture(solve, record, profile=False):
        import ctypes as C
        def tracer(count, n):
            return sc.kernel(spatial.simplex.lib, "trace_points",
                    [sc.P, sc.P, sc.P, C.c_int, C.c_int, C.c_int, sc.P],
                    [*sc.pointers(per_frame, spatial.alpha, solver._sweep_counter),
                     n, count, int(record), stamps.data_ptr() if profile else 0])
        stages = iter((tracer(count, 0), tracer(count, spatial.alpha.shape[0]))
                      for count in (0, sim.sweeps))
        def refine():
            before, after = next(stages)
            if profile:
                before()
            solve()
            after()
            spatial.publish()
        dat._refine = refine
        graph = gpu.Graph()
        with graph.capture():
            sim._advance()
        assert next(stages, None) is None
        return graph

    original = capture(spatial.solve, True)
    expected = []
    for frame in frames:
        original.replay()
        frame.copy_(per_frame)
        expected.append(sim.worlds[0].positions().copy())
    np.savez_compressed(out / "trajectory.npz", q=np.asarray(expected))
    assert np.ptp(expected[-1][:model.soft_vertex_count, 2]) < 1e-5
    graphs = [capture(solve, False) for solve in (alternate_solve, spatial.solve)]
    diagnostic = [capture(solve, False, True) for solve in (alternate_solve, spatial.solve)]
    stream = gpu.current_stream().cuda_stream
    events = [(checked(cuda.cudaEventCreate()), checked(cuda.cudaEventCreate())) for _ in frames]
    runs = []
    for run, k in enumerate((0, 1, 0, 1, 1, 0, 1, 0)):
        initial.restore()
        for f, (frame, (begin, end)) in enumerate(zip(frames, events)):
            per_frame.copy_(frame)
            checked(cuda.cudaEventRecord(begin, stream))
            (diagnostic if run < 2 else graphs)[k].replay()
            checked(cuda.cudaEventRecord(end, stream))
            if run < 2:
                profiles[k, f].copy_(stamps)
                np.testing.assert_array_equal(sim.worlds[0].positions(), expected[f])
        checked(cuda.cudaEventSynchronize(events[-1][1]))
        assert solver.integration.status.numpy()[0, 2] == 0
        np.testing.assert_array_equal(sim.worlds[0].positions(), expected[-1])
        times = [float(checked(cuda.cudaEventElapsedTime(a, b))) for a, b in events]
        runs.append(dict(backend=k, warmup=run<2, ms=np.mean(times), frames_ms=times))
    (out / "frames.json").write_text(json.dumps(runs))
    spans = np.diff(profiles.numpy(), axis=-1)[...,0]
    assert (spans > 0).all()
    np.save(out / "solver-ns.npy", spans)
    if repeat_impact:
        initial.restore()
        for frame in frames[:11]:
            per_frame.copy_(frame)
            graphs[1].replay()
        impact = Saved(device_buffers([sim]))
        schedule = [0, 1] + [0, 1, 1, 0] * 6
        samples = gpu.empty((len(schedule), 21, 2), dtype="int64")
        for i, k in enumerate(schedule):
            impact.restore()
            per_frame.copy_(frames[11])
            diagnostic[k].replay()
            samples[i].copy_(stamps)
        np.testing.assert_array_equal(sim.worlds[0].positions(), expected[11])
        elapsed = np.diff(samples.numpy(), axis=-1)[..., 0]
        assert (elapsed > 0).all()
        np.savez(out / "impact-samples.npz", backend=schedule[2:], ns=elapsed[2:])
    for a,b in events:
        checked(cuda.cudaEventDestroy(a))
        checked(cuda.cudaEventDestroy(b))


def check_point_warm(sim, control, warm, out):
    """Interleave frozen GPU solves; publish only the control on the impact frame."""
    sim.enable_graph()
    for _ in range(11):
        sim.step()
    solver = sim.solvers[0]
    backends = (control, warm)
    graphs = []
    repeats = 4
    for backend in backends:
        graph = sc.gpu.Graph()
        with graph.capture():
            for _ in range(repeats):
                backend.solve()
        graphs.append(graph)
    events = [checked(cuda.cudaEventCreate()) for _ in range(2)]
    stream = sc.gpu.current_stream().cuda_stream
    samples = []
    def refine():
        us = [[], []]
        for k in (0,1,1,0,0,1,1,0):
            checked(cuda.cudaEventRecord(events[0], stream))
            graphs[k].replay()
            checked(cuda.cudaEventRecord(events[1], stream))
            checked(cuda.cudaEventSynchronize(events[1]))
            us[k].append(1000 * checked(cuda.cudaEventElapsedTime(*events)) / repeats)
        offset = warm.simplex.lib.warm_offset() // 4
        pivots, repaired = map(int, warm.simplex.buffers[0][offset:offset+2].numpy())
        c, w = (b.alpha.numpy().astype(float) for b in backends)
        dx = solver.integration.displacement.numpy()[0,:warm.soft]
        difference = (c[:3*warm.soft]-w[:3*warm.soft]).reshape(-1,3)*dx
        audited = warm.audit(solver,None,len(samples))
        baseline = control.simplex
        if hasattr(baseline.lib, "warm_offset"):
            i = baseline.lib.warm_offset() // 4
            warm_steps, warm_status, _, cold_steps = map(int, baseline.buffers[0][i:i+4].numpy())
            control_steps = warm_steps if warm_status == 1 else cold_steps
        else:
            control_steps = int(baseline.buffers[0][1:2].numpy()[0])
        samples.append(dict(outer=len(samples), us=us, warm_steps=pivots, warm_status=repaired,
                            control_steps=control_steps,
                            max_cloth_delta_mm=float(np.max(abs(difference))*1000),
                            rigid_alpha_diff=float(np.max(abs(c[-2:]-w[-2:]))),
                            objective_diff=float(abs((c-w)@warm.weight.numpy())),
                            max_row_excess=float(audited[1]), oracle_gap=float(audited[2])))
        if repaired == -1:
            samples[-1]["fallback_steps"] = int(warm.simplex.buffers[0][offset+3:offset+4].numpy()[0])
        if repaired == 1 and hasattr(warm.simplex.lib, "repair_sm_offset"):
            i = warm.simplex.lib.repair_sm_offset() // 4
            count = warm.simplex.frontend[-1]
            samples[-1]["sm_per_block"] = warm.simplex.buffers[0][i:i+count].numpy().tolist()
        if repaired == 1 and hasattr(warm.simplex.lib,"objective_offset"):
            first = warm.simplex.lib.objective_offset()//4
            header = warm.simplex.buffers[-1][first-4:first+9].numpy()
            feasible_basis = np.isin(header[:4],[4,8])
            bounds = header[4:12].view(np.float64)
            samples[-1]["starting_corner"] = int(np.argmin(np.where(feasible_basis,bounds,np.inf)))
            samples[-1]["screened_rows"] = int(header[12])
        control.publish()
    solver.dat._refine=refine
    sim._advance()
    np.testing.assert_array_equal(sim.worlds[0].positions(),
        np.load(out.parent/'paired-final-audit/trajectory.npz')['q'][12])
    assert len(samples)==21
    (out/'calls.json').write_text(json.dumps(samples))
    for e in events:
        checked(cuda.cudaEventDestroy(e))
