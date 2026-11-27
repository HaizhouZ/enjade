"""Exercise the shared simplex inverse capacity, excess rows and deterministic ties."""
import argparse
import json
from pathlib import Path

from run_franka_gpu import gpu, np, setup_joint_dat_workspace
from franka_shared_simplex import SharedSimplex


def check(library, reference):
    _, _, _, sim, *_ = setup_joint_dat_workspace()
    joint = sim.solvers[0].joint_acceptance
    solvers = [SharedSimplex(joint, path) for path in (library, reference) if path is not None]
    for columns, repeats, connected in ((768, 1, True), (2, 32769, True), (65, 1, False)):
        # The optimum is 1/2 on these columns and the cap everywhere else.
        ids = np.repeat(np.arange(columns, dtype=np.int32), repeats)
        pairs = np.column_stack((ids, ids))
        coeff = np.zeros(pairs.shape, np.float32)
        coeff[:, 0] = 1
        bound = np.full(len(ids), 0.5, np.float32)
        if connected:
            adjacent = np.arange(columns - 1, dtype=np.int32)
            pairs = np.vstack((pairs, np.column_stack((adjacent, adjacent + 1))))
            coeff = np.vstack((coeff, np.tile(np.array([1, -1], np.float32), (len(adjacent), 1))))
            bound = np.r_[bound, np.full(len(adjacent), 0.25, np.float32)]

        rows = len(bound)
        joint.Raw[0, :, :rows].zero_()
        joint.Soft[0, :rows].copy_(coeff)
        joint.SoftId[0, :rows].copy_(pairs)
        joint.Bound[0, :rows].copy_(bound)
        joint.Rows.copy_([rows])
        joint.candidates.ActiveCount.zero_()
        joint.iteration.Caps.fill_(1)
        expected = np.ones(9 + joint.soft_count, np.float32)
        expected[9:9 + columns] = 0.5
        for solver in solvers:
            joint.integration.status.zero_()
            solver.stats.zero_()
            solver.solve()
            gpu.synchronize()
            factors = np.r_[joint.JointPrevious.numpy()[0], joint.integration.factors.numpy()[0, :joint.soft_count]]
            np.testing.assert_array_equal(factors.view(np.uint32), expected.view(np.uint32))
            assert solver.stats.numpy().tolist() == [0, columns, columns, 1, 0, 0]
        print(f"{columns} columns, {rows} rows, {columns} pivots: exact")


def check_spatial(library, source, reference, profile_output=None, benchmark_reference=None, benchmark_output=None, compare_input=None, compare_output=None):
    """Replay the failed LP in original row order, then compare to an independent LP solve."""
    from franka_shared_simplex import DeviceSimplex, Input
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    with np.load(source) as packet:
        columns, values, bounds, costs = (packet[k] for k in ('columns','values','bounds','costs'))
        row_capacity = int(packet['row_capacity']) if 'row_capacity' in packet else None
    rows = len(bounds)
    if row_capacity is None:
        # Earlier Franka packets saved the live endpoint count and graph capacity separately.
        run_file = source.with_name('run.json')
        simplex_file = source.with_name('simplex.json')
        row_capacity = rows
        if run_file.is_file() and simplex_file.is_file():
            capacity = json.loads(run_file.read_text()).get('cache_capacity')
            endpoints = json.loads(simplex_file.read_text()).get('retained_endpoints')
            if capacity is not None and endpoints is not None:
                row_capacity = rows - endpoints + 4 * capacity
    if row_capacity < rows:
        raise ValueError("Archived spatial row capacity is smaller than the live input")
    n = len(costs)
    # The native owner table contains two int32 indices per row.
    if columns.dtype.kind not in 'iu' or np.any(columns < 0) or np.any(columns > np.iinfo(np.int32).max):
        raise ValueError("Spatial columns must be representable as nonnegative int32 indices")
    bases = np.ascontiguousarray(columns[[0,7]].T, dtype=np.int32)
    slots = np.arange(14, dtype=np.int32)
    np.testing.assert_array_equal(columns, bases.T[slots//7]+slots[:,None]%7)
    packed = gpu.tensor(np.r_[np.ones(n,np.float32),np.zeros(9,np.float32),costs])
    owner = gpu.tensor(bases)
    coeff = gpu.empty((14 * row_capacity,), dtype="float64")
    coeff[:values.size].copy_(values.reshape(-1))
    rhs = gpu.tensor(bounds)
    size = gpu.tensor(np.array([rows],np.int32))
    zero = gpu.zeros((1,),dtype='int32')
    q = Input(owner.data_ptr(),coeff.data_ptr(),rhs.data_ptr(),packed.data_ptr(),0,0,0,0,
              14,n,size.data_ptr(),zero.data_ptr(),0,0,1.)
    for path in [reference,library] if reference else [library]:
        out = gpu.zeros((n,))
        dummy = gpu.zeros((9,))
        status = gpu.zeros((3,),dtype='int32')
        device = DeviceSimplex(path,q,row_capacity,dummy,out,status,8e-7,coefficient_workspace=coeff)
        device.solve()
        stats = device.stats.numpy()
        if path == reference:
            assert stats[0] == 1 and status.numpy()[2] & 32
        else:
            assert status.numpy()[2] == 0 and stats[0] == 0
    unit = out.numpy().astype(float)
    term, row = np.nonzero(values)
    A = coo_matrix((values[term,row],(row,columns[term,row])),shape=(rows,n)).tocsr()
    scale = np.abs(A).max(axis=1).toarray().ravel()
    scale[scale==0] = 1.
    oracle = linprog(-costs.astype(float),A_ub=A.multiply((1./scale)[:,None]),
                     b_ub=bounds/scale,bounds=(0.,1.),method='highs-ds',
                     options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert oracle.success, oracle.message
    assert unit.min() >= 0 and unit.max() <= 1
    excess = float(np.max(A@unit-bounds,initial=0))
    objective_error = abs(float(costs@unit)+oracle.fun)
    assert excess <= 8e-7 and objective_error <= 1e-5, (excess,objective_error)
    groups, mode, failed, steps, inverse_words = device.buffers[-1][:5].numpy().tolist()
    assert mode==2 and failed==0 and inverse_words>0
    result = dict(rows=rows, groups=groups, pivots=steps, materialized_inverse_bytes=8*inverse_words,
                  objective_gpu=float(costs@unit),objective_highs=float(-oracle.fun),
                  objective_error=objective_error,max_excess=excess)
    if compare_input:
        from cuda.bindings import runtime as cu
        with np.load(compare_input) as packet:
            comp_columns, comp_values, comp_bounds, comp_costs = (
                packet[k] for k in ("columns", "values", "bounds", "costs")
            )
            comp_capacity = int(packet["row_capacity"])
        np.testing.assert_array_equal(comp_costs, costs)
        comp_rows = len(comp_bounds)
        comp_bases = gpu.tensor(np.ascontiguousarray(comp_columns[[0, 7]].T, dtype=np.int32))
        comp_coeff = gpu.empty((14 * comp_capacity,), dtype="float64")
        comp_coeff[:comp_values.size].copy_(comp_values.reshape(-1))
        comp_rhs = gpu.tensor(comp_bounds)
        comp_size = gpu.tensor(np.array([comp_rows], np.int32))
        comp_q = Input(comp_bases.data_ptr(), comp_coeff.data_ptr(), comp_rhs.data_ptr(),
                       packed.data_ptr(), 0, 0, 0, 0, 14, n, comp_size.data_ptr(),
                       zero.data_ptr(), 0, 0, 1.)
        comp_out, comp_dummy, comp_status = gpu.zeros(n), gpu.zeros(9), gpu.zeros(3, dtype="int32")
        comp = DeviceSimplex(library, comp_q, comp_capacity, comp_dummy, comp_out,
                             comp_status, 8e-7, coefficient_workspace=comp_coeff)
        graphs = []
        for solver in (device, comp):
            graph = gpu.Graph()
            with graph.capture():
                solver.solve()
            graphs.append(graph)
        stream = gpu.current_stream().cuda_stream
        samples = []
        for repeat in range(14):
            for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                status.zero_()
                comp_status.zero_()
                start, end = cu.cudaEventCreate()[1], cu.cudaEventCreate()[1]
                cu.cudaEventRecord(start, stream)
                graphs[index].replay()
                cu.cudaEventRecord(end, stream)
                cu.cudaEventSynchronize(end)
                elapsed = float(cu.cudaEventElapsedTime(start, end)[1])
                cu.cudaEventDestroy(start)
                cu.cudaEventDestroy(end)
                actual = (out if index == 0 else comp_out).numpy()
                np.testing.assert_array_equal(actual, unit.astype(np.float32))
                assert not np.any((status if index == 0 else comp_status).numpy())
                if repeat >= 2:
                    samples.append(dict(variant=("original" if index == 0 else "deduplicated"), ms=elapsed))
        compare_output.parent.mkdir(parents=True, exist_ok=True)
        compare_output.write_text(json.dumps(dict(source=str(source), compare_input=str(compare_input),
                                                   result=result, samples=samples), indent=2))
    if benchmark_reference:
        from cuda.bindings import runtime as cu
        baseline_out = gpu.zeros((n,))
        baseline_status = gpu.zeros((3,), dtype="int32")
        baseline_dummy = gpu.zeros((9,))
        baseline = DeviceSimplex(benchmark_reference, q, row_capacity, baseline_dummy, baseline_out,
                                 baseline_status, 8e-7, coefficient_workspace=coeff)
        graphs = []
        for solver in (baseline, device):
            graph = gpu.Graph()
            with graph.capture():
                solver.solve()
            graphs.append(graph)
        samples = []
        stream = gpu.current_stream().cuda_stream
        for repeat in range(14):
            for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                status.zero_()
                baseline_status.zero_()
                start, end = cu.cudaEventCreate()[1], cu.cudaEventCreate()[1]
                cu.cudaEventRecord(start, stream)
                graphs[index].replay()
                cu.cudaEventRecord(end, stream)
                cu.cudaEventSynchronize(end)
                elapsed = float(cu.cudaEventElapsedTime(start, end)[1])
                cu.cudaEventDestroy(start)
                cu.cudaEventDestroy(end)
                actual = (baseline_out if index == 0 else out).numpy()
                np.testing.assert_array_equal(actual, unit.astype(np.float32))
                assert not np.any((baseline_status if index == 0 else status).numpy())
                if repeat >= 2:
                    samples.append(dict(variant=("baseline" if index == 0 else "candidate"), ms=elapsed))
        benchmark_output.parent.mkdir(parents=True, exist_ok=True)
        benchmark_output.write_text(json.dumps(dict(input=str(source), baseline=str(benchmark_reference),
                                                     candidate=str(library), result=result, samples=samples), indent=2))
    if profile_output:
        import ctypes as C
        from cuda.bindings import runtime as cu
        assert hasattr(device.lib, "read_vertex_profile")
        samples = []
        for i in range(8):
            assert device.lib.clear_vertex_profile() == 0
            status.zero_()
            start, end = cu.cudaEventCreate()[1], cu.cudaEventCreate()[1]
            stream = gpu.current_stream().cuda_stream
            cu.cudaEventRecord(start, stream)
            device.solve()
            cu.cudaEventRecord(end, stream)
            cu.cudaEventSynchronize(end)
            elapsed = float(cu.cudaEventElapsedTime(start, end)[1])
            cu.cudaEventDestroy(start)
            cu.cudaEventDestroy(end)
            profile = (C.c_ulonglong * 8)()
            assert device.lib.read_vertex_profile(profile) == 0
            actual = out.numpy()
            np.testing.assert_array_equal(actual, unit.astype(np.float32))
            assert not np.any(status.numpy())
            if i >= 2:
                samples.append(dict(ms=elapsed, clocks=list(profile)))
        profile_output.parent.mkdir(parents=True, exist_ok=True)
        profile_output.write_text(json.dumps(dict(input=str(source), library=str(library),
                                                   result=result, samples=samples), indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--spatial-input", type=Path)
    parser.add_argument("--profile-output", type=Path)
    parser.add_argument("--benchmark-reference", type=Path)
    parser.add_argument("--benchmark-output", type=Path)
    parser.add_argument("--compare-input", type=Path)
    parser.add_argument("--compare-output", type=Path)
    args = parser.parse_args()
    library = args.library.resolve()
    reference = args.reference.resolve() if args.reference else None
    if args.compare_input and not args.compare_output:
        parser.error("--compare-input requires --compare-output")
    if args.benchmark_reference and not args.benchmark_output:
        parser.error("--benchmark-reference requires --benchmark-output")
    if args.spatial_input:
        print(json.dumps(check_spatial(library,args.spatial_input,reference,args.profile_output,args.benchmark_reference,args.benchmark_output,args.compare_input,args.compare_output), indent=2))
    else:
        check(library,reference)
