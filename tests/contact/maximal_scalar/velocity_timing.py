"""Time the complete DAT and its stages on identical recorded G1 inputs."""
import ctypes
import json
from pathlib import Path
import numpy as np
from cuda.bindings import runtime as cuda

import shared_scenes as sc
from prediction_time import checked


def published_state(lp, joint):
    header = lp.simplex.buffers[0][:4].numpy()
    if header[3]:
        raise RuntimeError(f"G1 simplex reported status {header[3]}")
    return (lp.buffers[1].numpy().tobytes(), joint.rigid.anchor.numpy().tobytes(), int(header[1]))


def run(out,model,previous_library=None,trajectory=None):
    paths=sorted((sc.oracle.G1/'g1-resident-595e-check').glob('f*-c*.npz'))
    if trajectory is not None:
        paths = [trajectory.resolve(strict=True)]
    assert paths
    libraries=[sc.ASSEMBLY,sc.AXIS_ASSEMBLY,sc.BACKEND,sc.OWNER_BACKEND]
    variants = [("scalar", False, sc.BACKEND), ("velocity", "velocity", sc.OWNER_BACKEND)]
    if previous_library is not None:
        previous_library = previous_library.resolve(strict=True)
        libraries.append(previous_library)
        variants.append(("previous", "velocity", previous_library))
    with sc.ExperimentRecord(out,[__file__,sc.__file__,sc.G1,*libraries,*paths,
                                  Path(__file__).with_name('velocity.cuh'),
                                  Path(__file__).with_name('constraint_tableau.cuh')]) as record:
        sim=sc.fr.Simulation([sc.fr.Model.load(sc.G1)],dt=.02,sweeps=20,gravity=(0,0,-9.81),cache_capacity=4096,
                solver_options=sc.fr.SolverSettings(inner=10,linesearch=False,joint_dat=True,dat_max_passes=8,affine_bodies=True))
        record.case('g1-matched-velocity-timing',sim,sc.G1)
        solver=sim.solvers[0]; joint=solver.joint_acceptance
        if trajectory is not None:
            replay_trajectory(out, model, sim, variants, paths[0])
            return
        start=sc.gpu.empty_like(joint.rigid.anchor)
        held=[]; graphs={}
        for name, kind, library in variants:
            held.append(sc.bind_g1(sim, sim.worlds[0].model, model, None, kind, library))
            def cycle():
                joint.rigid.anchor.copy_(start)
                joint._call_primitive()
                joint.solve()
                joint.call_publish()
            for stage,fn in [('complete',cycle),('assembly',joint._call_primitive),('simplex',joint.solve)]:
                graph=sc.gpu.Graph()
                with graph.capture():
                    fn()
                graphs[name,stage]=graph
        stream=sc.gpu.current_stream()
        begin,end=[checked(cuda.cudaEventCreate()) for _ in range(2)]
        samples={}
        probe = None
        if previous_library is not None:
            probe = getattr(ctypes.CDLL(str(previous_library)), "read_pivot_timeline", None)
            if probe is not None:
                probe.argtypes = [ctypes.c_void_p]
                probe.restype = ctypes.c_int
        try:
            for path in paths:
                state=sc.oracle.read(path)
                start[0].copy_(state['qa'])
                joint.rigid.trial[0].copy_(state['qt'])
                measurements={}
                raw_times = {}
                for stage in ("complete", "assembly", "simplex"):
                    for round_id in range(9):
                        order = variants if round_id % 2 == 0 else reversed(variants)
                        for name, _, _ in order:
                            joint.rigid.anchor.copy_(start)
                            graphs[name, "assembly"].replay()
                            graph = graphs[name, stage]
                            graph.replay()
                            checked(cuda.cudaEventRecord(begin, stream.cuda_stream))
                            for _ in range(16):
                                graph.replay()
                            checked(cuda.cudaEventRecord(end, stream.cuda_stream))
                            checked(cuda.cudaEventSynchronize(end))
                            elapsed_us = 1000 * checked(cuda.cudaEventElapsedTime(begin, end)) / 16
                            if round_id:
                                raw_times.setdefault(name + "_" + stage + "_us", []).append(elapsed_us)
                    assert solver.integration.status.numpy()[0, 2] == 0
                if probe is not None and path.stem == "f14-c2":
                    traces = np.empty((7, 65, 24, 12), dtype=np.uint64)
                    joint.rigid.anchor.copy_(start)
                    graphs["previous", "assembly"].replay()
                    for trace in traces:
                        graphs["previous", "simplex"].replay()
                        sc.gpu.current_stream().synchronize()
                        if probe(trace.ctypes.data):
                            raise RuntimeError("Failed to read the G1 pivot timeline")
                    np.savez_compressed(out / "f14-c2-pivot-timeline.npz", traces=traces)
                measurements.update({k: float(np.median(v)) for k, v in raw_times.items()})
                if previous_library is not None:
                    states = {}
                    for (name, _, _), lp in zip(variants, held):
                        graphs[name, "complete"].replay()
                        states[name] = published_state(lp, joint)
                    measurements["pivots"] = {name: state[2] for name, state in states.items()}
                    measurements["equal_to_previous"] = dict(zip(("factors", "pose", "pivots"),
                        (a == b for a, b in zip(states["velocity"], states["previous"]))))
                measurements["repeats_us"] = raw_times
                samples[path.stem]=measurements
            (out/'timing.json').write_text(json.dumps(samples,indent=2))
        finally:
            checked(cuda.cudaEventDestroy(begin));checked(cuda.cudaEventDestroy(end))

def replay_trajectory(out, model, sim, variants, path):
    with np.load(path) as data:
        qa, qt = data["qa"], data["qt"]
    joint = sim.solvers[0].joint_acceptance
    shape = tuple(joint.rigid.anchor.shape[1:])
    if qa.shape != qt.shape or qa.shape[1:] != shape or not len(qa) or len(qa) % 21:
        raise ValueError("Expected 21 anchor/trial pairs per G1 frame")
    frames = len(qa) // 21
    full_a, full_t = [sc.gpu.tensor(v.reshape(frames, 21, *shape)) for v in (qa, qt)]
    stage_a, stage_t = [sc.gpu.empty_like(v[0]) for v in (full_a, full_t)]
    buffers, graphs, single_call = [], {}, {}
    for name, kind, library in variants:
        buffers.append(sc.bind_g1(sim, sim.worlds[0].model, model, None, kind, library))
        def call(i):
            joint.rigid.anchor[0].copy_(stage_a[i])
            joint.rigid.trial[0].copy_(stage_t[i])
            joint._call_primitive()
            joint.solve()
            joint.call_publish()

        graph = sc.gpu.Graph()
        with graph.capture():
            for i in range(21):
                call(i)
        graphs[name] = graph
        graph = sc.gpu.Graph()
        with graph.capture():
            call(0)
        single_call[name] = graph
    stream = sc.gpu.current_stream().cuda_stream
    begin, end = [checked(cuda.cudaEventCreate()) for _ in range(2)]
    times = {name: [] for name in graphs}
    try:
        for repeat in range(6):
            order = list(graphs)
            for frame in range(frames):
                stage_a.copy_(full_a[frame])
                stage_t.copy_(full_t[frame])
                # Rotate which variant is first at each frame and repetition.
                first = (frame + repeat) % len(order)
                for name in order[first:] + order[:first]:
                    checked(cuda.cudaEventRecord(begin, stream))
                    graphs[name].replay()
                    checked(cuda.cudaEventRecord(end, stream))
                    checked(cuda.cudaEventSynchronize(end))
                    if repeat:
                        times[name].append(float(checked(cuda.cudaEventElapsedTime(begin, end))))
        for lp in buffers:
            stats = lp.simplex.stats.numpy()
            if stats[0] or stats[3] != 6 * len(qa):
                raise RuntimeError(f"DAT replay failed with solver statistics {stats}")
        if sim.solvers[0].integration.status.numpy()[0, 2]:
            raise RuntimeError("G1 replay reported a solver failure")
        medians = {name: np.median(np.reshape(v, (-1, frames)), axis=0) for name, v in times.items()}
        worst = int(np.argmax(medians["velocity"] - medians["scalar"]))
        calls = []
        for i in range(21):
            stage_a[0].copy_(full_a[worst, i])
            stage_t[0].copy_(full_t[worst, i])
            samples = {name: [] for name in graphs}
            for lp in buffers:
                lp.simplex.stats.zero_()
            for repeat in range(6):
                first = (i + repeat) % len(order)
                for name in order[first:] + order[:first]:
                    checked(cuda.cudaEventRecord(begin, stream))
                    for _ in range(8):
                        single_call[name].replay()
                    checked(cuda.cudaEventRecord(end, stream))
                    checked(cuda.cudaEventSynchronize(end))
                    if repeat:
                        samples[name].append(125 * checked(cuda.cudaEventElapsedTime(begin, end)))
            item = {}
            for name, lp in zip(order, buffers):
                stats = lp.simplex.stats.numpy()
                if stats[0] or stats[3] != 48:
                    raise RuntimeError(f"Failed G1 frame {worst}, call {i}, {name}: {stats}")
                item[name] = dict(dat_us=float(np.median(samples[name])), pivots=int(stats[2]))
            calls.append(item)
        if sim.solvers[0].integration.status.numpy()[0, 2]:
            raise RuntimeError("Failed isolated G1 call replay")
        (out / "worst-frame.json").write_text(json.dumps(dict(frame=worst, calls=calls), indent=2))
        if "previous" in single_call:
            comparisons = ("velocity", "previous")
            variants_by_name = dict(zip(order, buffers))
            differences = {"factors": [], "pose": [], "pivots": []}
            for frame in range(frames):
                for i in range(21):
                    stage_a[0].copy_(full_a[frame, i])
                    stage_t[0].copy_(full_t[frame, i])
                    states = []
                    for name in comparisons:
                        single_call[name].replay()
                        lp = variants_by_name[name]
                        states.append(published_state(lp, joint))
                    for key, left, right in zip(differences, *states):
                        if left != right:
                            differences[key].append((frame, i))
            (out / "comparison.json").write_text(json.dumps(
                {"calls": len(qa), "differing_calls": differences}, indent=2))
    finally:
        checked(cuda.cudaEventDestroy(begin))
        checked(cuda.cudaEventDestroy(end))
    result = {}
    for name, values in times.items():
        samples = np.array(values).reshape(-1, frames)
        per_frame = np.median(samples, axis=0)
        result[name] = dict(mean_ms=float(per_frame.mean()), per_frame_ms=per_frame.tolist(),
                            repeats_ms=samples.tolist())
    (out / "trajectory-timing.json").write_text(json.dumps(result, indent=2))
