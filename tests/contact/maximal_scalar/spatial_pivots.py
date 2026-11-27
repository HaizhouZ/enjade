"""Replay Franka row assemblies on identical GPU simplex implementations."""
import ctypes as C
import hashlib
import json
from pathlib import Path

import numpy as np
from cuda.bindings import runtime as cuda

from prediction_time import checked
from shared_scenes import DeviceSimplex, ExperimentRecord, Input, OWNER_BACKEND, P, gpu


class Replay:
    def __init__(self, library, rows, costs, owner_columns=False):
        values, columns, bounds = rows
        n=len(costs)
        packed=np.r_[np.ones(n,'f'),np.zeros(9,'f'),costs]
        if owner_columns:
            bases=columns[[0,7]].T.copy()
            slots=np.arange(14,dtype='i')
            np.testing.assert_array_equal(bases.T[slots//7]+slots[:,None]%7,columns)
            columns=bases
        self.inputs=[gpu.tensor(np.ascontiguousarray(v)) for v in
                     (values,columns,bounds,packed,np.array([len(bounds)],'i'),np.zeros(1,'i'))]
        a,j,b,c,count,zero=[v.data_ptr() for v in self.inputs]
        self.out=gpu.empty((n,))
        self.status=gpu.zeros((3,),dtype='int32')
        self.dummy=gpu.empty((9,))
        q=Input(j if owner_columns else 0,a,b,c,0,0 if owner_columns else j,0,0,14,n,count,zero,0,0,1.)
        self.lp=DeviceSimplex(library,q,len(bounds),self.dummy,self.out,self.status,8e-7)
        self.graph=gpu.Graph()
        with self.graph.capture(): self.lp.solve()
        self.times=[]

    def inspect(self, expected, source):
        stats=self.lp.stats.numpy()
        if stats[0] or self.status.numpy()[2]:
            raise RuntimeError(f"simplex failed: {stats}")
        np.testing.assert_array_equal(self.out.numpy().view('u1'),expected.view('u1'))
        steps=int(stats[2])
        result=dict(steps=steps,columns=int(stats[1]),kept=int(self.lp.buffers[4].item()),
                    event_ms=self.times,median_ms=float(np.median(self.times)),solution_bytes_equal=True)
        group_info=getattr(self.lp.lib,"read_component_info",None)
        if group_info:
            self.graph.replay()
            gpu.current_stream().synchronize()
            table=np.empty((768,5),dtype=np.int32)
            group_info.argtypes=[P]
            if group_info(table.ctypes.data):raise RuntimeError("Cannot read component timings")
            result["components"]=table[:table[0,0],1:].tolist()
        probe=getattr(self.lp.lib,'read_pivot_trace',None)
        if probe:
            # A module owns one trace. Read it immediately after replaying this input.
            stamps=np.empty((steps,16,8),'u8'); ids=np.empty((steps,4),'i'); numbers=np.empty((steps,3))
            probe.argtypes=[P,P,P,C.c_int]
            phases=[]
            previous=None
            for _ in range(5):
                self.graph.replay()
                gpu.current_stream().synchronize()
                err=probe(stamps.ctypes.data,ids.ctypes.data,numbers.ctypes.data,steps)
                if err: raise RuntimeError(f"pivot trace failed: {err}")
                if previous is not None: np.testing.assert_array_equal(ids,previous)
                previous=ids.copy()
                phases.append(np.diff(stamps.astype('i8').max(1),axis=1).sum(0)*.001)
            if source is not None:
                for k in (0,1):
                    mask=ids[:,k]>=0
                    ids[mask,k]=source[ids[mask,k]]
            result['ids']=ids.tolist();result['gain_dual_step_direction']=numbers.tolist()
            result['phase_us']=dict(zip(('price','barrier','enter','direction','ratio','inverse','state'),
                                        np.median(phases,axis=0)))
        return result


def sample_hold_calls(device, candidate, start, end, begin, stop, measure):
    stages = candidate.stages
    previous = start
    try:
        for frame in [start+1,*range(start+120,end+1,120)]:
            if frame>previous+1:
                device.launch(frame-previous-1)
                assert device.result()["completed"]==frame-1
            candidate.stages=(*stages[:begin],lambda: measure(frame),*stages[stop:])
            device._frame()
            assert not device.result()["error"]
            device.state[1:2].fill_(frame)
            previous = frame
    finally:
        candidate.stages=stages


def inspect_hold_relaxation(candidate):
    count, _, coeff, bounds, *_ = candidate.packed_rows
    m=int(count.item())
    cols=candidate.host_columns(m)
    vals=coeff[:14*m].numpy().reshape(14,m)
    rhs=bounds[:m].numpy()
    expected=candidate.unit.numpy()
    costs=candidate.costs.numpy()
    scale=np.abs(vals).max(axis=0)
    # A subset gives an upper bound on the full maximization. A solution
    # feasible on every original row attains that bound to solver precision.
    keep=vals.sum(axis=0)-rhs>1e-10*scale
    rounds=[]
    for _ in range(4):
        if keep.any():
            trial=Replay(candidate.device.lib._name,(vals[:,keep],cols[:,keep],rhs[keep]),costs)
            trial.graph.replay()
            if trial.status.numpy()[2] or trial.lp.stats.numpy()[0]:
                rounds.append(dict(rows=int(keep.sum()),failed=True))
                break
            result=trial.out.numpy()
        else:
            result=np.ones_like(expected)
        residual=(vals*result[cols]).sum(axis=0)-rhs
        add=(residual>candidate.device.tolerance) & ~keep
        rounds.append(dict(rows=int(keep.sum()),add=int(add.sum()),
                           residual=float(residual.max()),objective_delta=float(costs.astype('d')@(result-expected)),
                           exact=bool(np.array_equal(result,expected)),changed=int(np.count_nonzero(result!=expected))))
        if not add.any():
            break
        keep|=add
    # Drop every body-face and joint row, retaining all endpoint constraints.
    # Recheck the resulting upper-bound solution against the omitted original rows.
    first_mesh=sum(candidate.packed_rows[-2:])
    mesh=dict(rows=m-first_mesh)
    result=np.ones_like(expected)
    if first_mesh<m:
        replay=Replay(candidate.device.lib._name,(vals[:,first_mesh:],cols[:,first_mesh:],rhs[first_mesh:]),
                      costs,candidate.owner_columns)
        replay.graph.replay()
        if replay.status.numpy()[2] or replay.lp.stats.numpy()[0]:
            return rounds,dict(mesh,failed=True)
        result=replay.out.numpy()
    residual=-rhs.copy()
    for col,coef in zip(cols,vals,strict=True):
        residual+=coef*result[col]
    mesh.update(exact=np.array_equal(result,expected),failed=False,
                violations=int((residual>candidate.device.tolerance).sum()),
                max_omitted_violation=float(np.maximum(0.,residual[:first_mesh]).max(initial=0.)),
                objective_delta=float(costs.astype('d')@(result.astype('d')-expected)))
    return rounds,mesh


def compare_hold_scalar(device, candidate, scalar, native_rows, output, start, end, inspect_relaxation=False):
    joint = scalar.j
    # Capture the ordinary scalar solve with private outputs. Its publisher would
    # otherwise overwrite the physical cloth factors before the spatial accept.
    outputs = [gpu.empty_like(joint.JointPrevious), gpu.empty_like(joint.integration.factors)]
    assembly = [(scalar.path, native_rows, scalar.assemble), (joint.call_path, *candidate.stages[:-2])]
    solves = [scalar.solver.solve, candidate.device.solve]
    graphs = {}
    repeats = 3
    for i in range(2):
        original = scalar.solver.args[-4:-2]
        try:
            if i==0:
                scalar.solver.args[-4:-2] = [t.data_ptr() for t in outputs]
            for phase, steps in (("assembly",assembly[i]),("simplex",(solves[i],)),
                                 ("combined",(*assembly[i],solves[i]))):
                graph = gpu.Graph()
                with graph.capture():
                    for _ in range(repeats):
                        for step in steps:
                            step()
                graphs[i,phase] = graph
        finally:
            scalar.solver.args[-4:-2] = original
    prepare_chords = candidate.stages[1]
    part_graphs = {}
    for name, step in zip(("path", "modes", "box_cost", "joint_rows", "select", "pack"), assembly[1], strict=True):
        graph = gpu.Graph()
        with graph.capture():
            for _ in range(8):
                step()
        part_graphs[name] = graph
    events = [checked(cuda.cudaEventCreate()) for _ in range(2)]
    stream = gpu.current_stream().cuda_stream
    samples = []
    probe = getattr(candidate.device.lib, "read_hold_stages", None)
    traces = []
    if probe is not None:
        probe.argtypes = [P]
        probe.restype = C.c_int
    def measure(frame):
        sample = dict(frame=frame, call=len(samples)%6, pairs=int(candidate.live_count.item()))
        graphs[1,"assembly"].replay()
        parts = {name: [] for name in part_graphs}
        for r in range(5):
            for name in (part_graphs if r % 2 == 0 else reversed(part_graphs)):
                if name == "select":
                    prepare_chords()  # Refresh chords in assembly scratch outside the timed interval.
                checked(cuda.cudaEventRecord(events[0],stream))
                part_graphs[name].replay()
                checked(cuda.cudaEventRecord(events[1],stream))
                checked(cuda.cudaEventSynchronize(events[1]))
                if r:
                    parts[name].append(1000*checked(cuda.cudaEventElapsedTime(*events))/8)
        sample["spatial_assembly_us"] = {name: float(np.median(times)) for name,times in parts.items()}
        for phase in ("assembly","simplex","combined"):
            values = [[],[]]
            for r in range(6):
                for i in ((0,1) if r%2==0 else (1,0)):
                    if phase=="simplex":
                        graphs[i,"assembly"].replay()
                    checked(cuda.cudaEventRecord(events[0],stream))
                    graphs[i,phase].replay()
                    checked(cuda.cudaEventRecord(events[1],stream))
                    checked(cuda.cudaEventSynchronize(events[1]))
                    if r>=2:
                        values[i].append(1000*checked(cuda.cudaEventElapsedTime(*events))/repeats)
            sample[phase]=dict(zip(("scalar_us","spatial_us"),map(lambda v:float(np.median(v)),values)))
        for name,lp in (("scalar",scalar.solver),("spatial",candidate.device)):
            h=lp.buffers[0][:4].numpy()
            if h[3] or lp.stats.numpy()[0] or joint.integration.status.numpy()[0,2]:
                raise RuntimeError(f"Invalid {name} comparison at {frame}: {h}")
            sample[name+"_pivots"]=int(h[1])
        if inspect_relaxation:
            sample["relaxation"],sample["mesh_relaxation"]=inspect_hold_relaxation(candidate)
        if probe is not None:
            trace = np.empty((32,32),dtype="u8")
            if probe(trace.ctypes.data):
                raise RuntimeError("Cannot read spatial solve stage timestamps")
            traces.append(trace)
        samples.append(sample)
    try:
        sample_hold_calls(device,candidate,start,end,0,len(candidate.stages)-1,measure)
        assert len(samples)==66
        if traces:
            np.savez_compressed(output/"spatial-stage-traces.npz",traces=traces)
        (output/"scalar-stages.json").write_text(json.dumps(samples,indent=2))
    finally:
        for event in events: checked(cuda.cudaEventDestroy(event))


def compare_hold_stages(device, candidate, previous_library, output, start, end, other=None, different_basis=False):
    stages = candidate.stages
    if other is None:
        paths = [(candidate.bind_select(C.CDLL(str(previous_library))),), (stages[3],)]
        begin, stop, filename = 3, 4, "paired-selection.json"
    else:
        # Both assemblers read the same anchor, trial, displacement and native candidates.
        # Publication writes those fields and runs exactly once after the comparison.
        paths = [other.stages[:-1], stages[:-1]]
        begin, stop, filename = 0, len(stages)-1, "paired-dat.json"
    groups = {"full": paths}
    if other is not None:
        groups.update(assembly=[lp.stages[:-2] for lp in (other,candidate)],
                      simplex=[(lp.device.solve,) for lp in (other,candidate)],
                      joint_rows=[(lp.stages[2],) for lp in (other,candidate)],
                      pack=[(lp.stages[4],) for lp in (other,candidate)])
    graphs = {}
    for name, pair in groups.items():
        launches = 2 if name=="full" and other is not None else 8
        for i,path in enumerate(pair):
            graph = gpu.Graph()
            with graph.capture():
                for _ in range(launches):
                    for stage in path:
                        stage()
            graphs[name,i] = graph, launches
    events = [checked(cuda.cudaEventCreate()) for _ in range(2)]
    samples = []
    def compare(frame):
        counts = int(candidate.live_count.item())
        results = []
        steps = []
        units = []
        for i,(path,live) in enumerate(zip(paths,(other or candidate,candidate))):
            if other is not None:
                graphs["full",i][0].replay()
            else:
                for stage in path: stage()
            n = int(live.selected_count.item())
            assert 0 <= n <= 4*counts
            results.append(live.endpoint_ids[:n].numpy() if n else np.empty(0,"i"))
            if other is not None:
                units.append(live.unit.numpy().view("u1"))
                header = live.device.buffers[0][:4].numpy()
                assert header[3] == 0
                steps.append(int(header[1]))
        np.testing.assert_array_equal(results[0],results[1])
        if units:
            np.testing.assert_array_equal(*units)
            if not different_basis:
                assert steps[0] == steps[1]
        packed_equal = {}
        row_counts = {}
        if other is not None and candidate.owner_columns and other.owner_columns:
            lengths = [int(lp.packed_rows[0].item()) for lp in (candidate, other)]
            same_rows = lengths[0] == lengths[1]
            host = {}
            for i, (name, width) in enumerate((("owners",2),("coefficients",14),("bounds",1)), 1):
                data = candidate.packed_rows[i][:width*lengths[0]].numpy()
                packed_equal[name] = same_rows and np.array_equal(
                    data.view("u1"), other.packed_rows[i][:width*lengths[1]].numpy().view("u1"))
                host[name] = data
            box, joints = candidate.packed_rows[-2:]
            coefs = host["coefficients"].reshape(14,lengths[0])
            # Match the native raw-row corner scan, starting at minus the bound.
            residual = -host["bounds"]
            for plane in coefs:
                residual += plane
            scale = np.abs(coefs).max(axis=0)
            for name,section in (("box",slice(0,box)),("joint",slice(box,box+joints)),("mesh",slice(box+joints,None))):
                row_counts[name] = dict(total=len(scale[section]),nonzero=int((scale[section]>0).sum()),
                                        corner_violated=int((residual[section]>1.e-10*scale[section]).sum()))
            if box:
                rigid_start = int(host["owners"][:2*box].min())
                factors = units[-1].view(np.float32).ravel()
                row_counts["rigid_factors_below_one"] = int(np.count_nonzero(factors[rigid_start:]<1.))
        timings = {}
        for name in groups:
            times = [[],[]]
            for repeat in range(8):
                for i in ((0,1) if repeat%2==0 else (1,0)):
                    graph, launches = graphs[name,i]
                    checked(cuda.cudaEventRecord(events[0],gpu.current_stream().cuda_stream))
                    graph.replay()
                    checked(cuda.cudaEventRecord(events[1],gpu.current_stream().cuda_stream))
                    checked(cuda.cudaEventSynchronize(events[1]))
                    if repeat>=2:
                        times[i].append(1000*checked(cuda.cudaEventElapsedTime(*events))/launches)
            timings[name] = dict(zip(("previous_us","current_us"),(float(np.median(v)) for v in times)))
        samples.append(dict(frame=frame,call=len(samples)%6,pairs=counts,selected=len(results[0]),
                            **({"packed_equal": packed_equal,"row_counts":row_counts} if packed_equal else {}),
                            **({"pivots": steps[1], "previous_pivots": steps[0]} if steps else {}),
                            **timings.pop("full"), **timings))
    try:
        sample_hold_calls(device, candidate, start, end, begin, stop, compare)
        assert len(samples)==66
    finally:
        for event in events: checked(cuda.cudaEventDestroy(event))
    (output/filename).write_text(json.dumps(dict(capacity=candidate.pair_capacity,
                                                              samples=samples),indent=2))


class HoldPivotComparison:
    """Replay the final DAT input of each hold interval without changing simulation state."""
    def __init__(self, live, old_library):
        self.live = live
        self.cases = []
        rows = live.packed_rows[2].numel() // 14
        for library in (old_library, Path(live.device.lib._name)):
            out = gpu.empty(live.unit.shape)
            status = gpu.zeros((3,), dtype="int32")
            dummy = gpu.empty((9,))
            lp = DeviceSimplex(library, live.device.q, rows, dummy, out, status, live.device.tolerance)
            graph = gpu.Graph()
            with graph.capture():
                lp.solve()
            self.cases.append((graph, lp, dummy, out, status))
        self.events = [checked(cuda.cudaEventCreate()) for _ in range(2)]
        self.records = []

    def sample(self, frame):
        expected = self.live.unit.numpy()
        samples = [[], []]
        for repeat in range(12):
            for i in ((0,1) if repeat % 2 == 0 else (1,0)):
                graph = self.cases[i][0]
                checked(cuda.cudaEventRecord(self.events[0], gpu.current_stream().cuda_stream))
                graph.replay()
                checked(cuda.cudaEventRecord(self.events[1], gpu.current_stream().cuda_stream))
                checked(cuda.cudaEventSynchronize(self.events[1]))
                if repeat >= 2:
                    samples[i].append(1000 * checked(cuda.cudaEventElapsedTime(*self.events)))
        steps = []
        for _, lp, _, out, status in self.cases:
            np.testing.assert_array_equal(out.numpy().view("u1"), expected.view("u1"))
            assert not status.numpy().any() and not lp.stats.numpy()[0]
            steps.append(int(lp.buffers[0][1].item()))
        assert steps[0] == steps[1]
        m = int(self.live.packed_rows[0].item())
        work = self.cases[0][1].buffers[0][:5].numpy()
        self.records.append(dict(frame=frame, pivots=steps[0], rows=m, movable=int(work[0]),
                                 retained=int(self.cases[0][1].buffers[4].item()),
                                 previous_us=samples[0], candidate_us=samples[1]))

    def finish(self, output):
        for event in self.events:
            checked(cuda.cudaEventDestroy(event))
        (output / "paired-pivots.json").write_text(json.dumps(self.records))


def replay(directory, libraries, out, owner_columns=False):
    directory=directory.resolve()
    if directory.is_file():
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix

        libs = libraries or [OWNER_BACKEND.with_name('libspatial_simplex.so')]
        results = {}
        with ExperimentRecord(out,[__file__, directory, *libs]), np.load(directory) as d:
            values, columns, bounds, costs = (d[k] for k in ("values","columns","bounds","costs"))
            h,r = np.nonzero(values)
            A = coo_matrix((values[h,r], (r,columns[h,r])),shape=(len(bounds),len(costs))).tocsr()
            oracle = linprog(-costs.astype(float),A_ub=A,b_ub=bounds,bounds=(0,1),method="highs-ds")
            assert oracle.success
            for lib in libs:
                lp = Replay(lib, (values,columns,bounds), costs,owner_columns)
                first = None
                for _ in range(32 if owner_columns else 3):
                    lp.graph.replay()
                    x = lp.out.numpy()
                    assert not lp.status.numpy()[2] and not lp.lp.stats.numpy()[0], lp.lp.stats.numpy()
                    if first is not None: np.testing.assert_array_equal(first,x)
                    first = x.copy()
                gap = abs(costs.astype(float) @ x + oracle.fun)
                err = max(0.,float(np.max(A@x.astype(float)-bounds)))
                assert gap<1e-5 and err<=lp.lp.tolerance and np.all((x>=0)&(x<=1))
                results[str(lib)] = dict(objective_gap=gap,max_original_violation=err,
                    stats=lp.lp.stats.numpy().tolist(), solution_sha256=hashlib.sha256(x.tobytes()).hexdigest())
            (out/"pivots.json").write_text(json.dumps(results,indent=2))
        return
    native=directory/'device-rows.npz'; host=directory/'reference-rows.npz'
    stages=directory/'spatial-franka.json'
    libraries=[p.resolve(strict=True) for p in libraries] or [OWNER_BACKEND.with_name('libspatial_simplex.so')]
    with ExperimentRecord(out,[__file__,native,host,stages,*libraries]) as record:
        with np.load(native) as d, np.load(host) as h:
            costs=d['costs']; expected=d['solution']
            np.testing.assert_array_equal(costs,h['costs'])
            keys=('values','columns','bounds')
            native_rows=tuple(d[k] for k in keys);host_rows=tuple(h[k] for k in keys)
            src=h['source']
        m=len(native_rows[2])
        padded=tuple(np.zeros_like(v) for v in native_rows)
        for left,right in zip(padded,host_rows):left[...,src]=right
        data=dict(reference=(host_rows,src),device=(native_rows,None))
        if owner_columns:
            data['device_owner']=(native_rows,None)
        if any('probe' in p.stem for p in libraries):
            data['reference_padded']=(padded,None)
            counts=json.loads(stages.read_text()); end=m-counts['priced_mesh_rows']
            for name,start,stop in [('box',0,end-counts['joint_rows']),('joints',end-counts['joint_rows'],end),
                                    ('mesh',end,m)]:
                rows=tuple(v.copy() for v in padded)
                for dest,v in zip(rows,native_rows):dest[...,start:stop]=v[...,start:stop]
                data['device_'+name]=(rows,None)
        samples={}
        for lib in libraries:
            for name,(rows,source) in data.items():
                if name not in ('reference','device','device_owner') and 'probe' not in lib.stem:continue
                if name=='device_owner' and not hasattr(C.CDLL(str(lib)), 'spatial_pack_owner_velocity'):
                    raise ValueError(f'Library does not support owner-based columns: {lib}')
                samples[lib.name+'/'+name]=(Replay(lib,rows,costs,name=='device_owner'),source)
        if owner_columns:
            # Keep identical addresses as well as values. A different placement
            # of the large basis workspace can change cache behavior by itself.
            for name in data:
                cases=[exp for k,(exp,_) in samples.items() if k.endswith('/'+name)]
                if not cases:continue
                first=cases[0]
                for exp in cases[1:]:
                    if ([b.numel() for b in exp.lp.buffers] != [b.numel() for b in first.lp.buffers]
                            or exp.lp.frontend != first.lp.frontend):
                        raise ValueError("Matched-address replay needs compatible solver workspaces")
                    exp.out,exp.status=first.out,first.status
                    exp.lp.q,exp.lp.args,exp.lp.buffers,exp.lp.stats=first.lp.q,first.lp.args,first.lp.buffers,first.lp.stats
                    exp.graph=gpu.Graph()
                    with exp.graph.capture():
                        exp.lp.solve()
                events=[checked(cuda.cudaEventCreate()) for _ in range(1+4*len(cases))]
                try:
                    for exp in cases:exp.graph.replay()
                    for rep in range(20):
                        order=list(range(len(cases)))
                        if rep%2:order.reverse()
                        order=(order+order[::-1])*2
                        stream=gpu.current_stream().cuda_stream
                        checked(cuda.cudaEventRecord(events[0],stream))
                        for i,k in enumerate(order):
                            cases[k].graph.replay()
                            checked(cuda.cudaEventRecord(events[i+1],stream))
                        checked(cuda.cudaEventSynchronize(events[-1]))
                        if rep>=3:
                            durations=[checked(cuda.cudaEventElapsedTime(a,b)) for a,b in zip(events,events[1:])]
                            for k,exp in enumerate(cases):
                                exp.times.append(float(np.mean([v for i,v in zip(order,durations) if i==k])))
                finally:
                    for event in events:checked(cuda.cudaEventDestroy(event))
            result={}
            for name,(exp,source) in samples.items():
                exp.status.zero_()
                exp.lp.stats.zero_()
                exp.graph.replay()
                result[name]=exp.inspect(expected,source)
            result['same_device_addresses']=True
        else:
            events=[checked(cuda.cudaEventCreate()) for _ in range(2)]
            try:
                for repeat in range(10):
                    for exp,_ in (samples.values() if repeat%2==0 else reversed(samples.values())):
                        checked(cuda.cudaEventRecord(events[0],gpu.current_stream().cuda_stream))
                        exp.graph.replay()
                        checked(cuda.cudaEventRecord(events[1],gpu.current_stream().cuda_stream))
                        checked(cuda.cudaEventSynchronize(events[1]))
                        if repeat: exp.times.append(checked(cuda.cudaEventElapsedTime(*events)))
                result={name:exp.inspect(expected,source) for name,(exp,source) in samples.items()}
            finally:
                for event in events:checked(cuda.cudaEventDestroy(event))
        result['solution_sha256']=hashlib.sha256(expected.tobytes()).hexdigest()
        (out/'pivots.json').write_text(json.dumps(result))
