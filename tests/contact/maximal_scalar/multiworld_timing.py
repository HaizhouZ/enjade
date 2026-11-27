"""Measure the existing per-world cooperative simplex on a single GPU."""
import json
from pathlib import Path

import numpy as np
from cuda.bindings import runtime as cuda

import shared_scenes as sc
from cartesian_points import CartesianPoints, LIBRARY, SOURCES
from point_support import search_kernels
from prediction_time import checked
from recovery_timing import Saved, device_buffers


def measure(worlds, stagger, out, full_trajectory=False, velocity_reference=None):
    out.mkdir(parents=True, exist_ok=False)
    velocity = velocity_reference is not None
    library = LIBRARY.with_name("libvelocity_mesh.so" if velocity else "libcartesian_warm_resident.so")
    reference = velocity_reference or sc.ROOT / "outputs/maximal-scalar-videos/impact-resolution/ws4-verified-audit/trajectory.npz"
    support = "body_box_support" if velocity else "box_support"
    positions = np.load(reference)["q"]
    frames = 200 if full_trajectory else 8
    first = [0 if full_trajectory else 11 + (3*i if stagger else 0) for i in range(worlds)]
    if max(first) + frames >= len(positions):
        raise ValueError("Staggered timing window exceeds the audited trajectory")
    sources = [__file__, *SOURCES, sc.SANDWICH, library, reference, library.parent / (support + ".so")]
    sources += [Path(__file__).with_name(n) for n in ("point_support.py", "recovery_timing.py", "cartesian_warm.cuh")]
    if velocity:
        from velocity_mesh import VelocityMesh
        sources.extend(Path(__file__).with_name(n) for n in ("velocity_mesh.py", "abd_velocity.cuh", "velocity.cuh",
                "mesh_velocity_certificate.cuh", "mesh_pair_selection.cuh"))
    with sc.ExperimentRecord(out, sources) as record:
        models = [sc.fr.Model.load(sc.SANDWICH) for _ in range(worlds)]
        with search_kernels(library.parent, support):
            sim = sc.fr.Simulation(models, dt=.01, gravity=(0,0,-9.81), sweeps=20,
                    batch_execution="concurrent", cache_capacity=16384,
                    solver_options=sc.fr.SolverSettings(inner=10, linesearch=True, affine_bodies=True,
                                                        dat_max_passes=8))
        record.case("sandwich-multiworld-resident", sim, sc.SANDWICH)
        formulation = VelocityMesh if velocity else CartesianPoints
        solvers = [formulation(s, m, library) for s, m in zip(sim.solvers, models)]
        for s, lp in zip(sim.solvers, solvers):
            s.dat._refine = lp.refine
        # Position each world before the timed window, including any phase offsets.
        for i,s in enumerate(sim.solvers):
            graph = sc.gpu.Graph()
            with graph.capture():
                s.advance(sim.sweeps)
            for _ in range(first[i]):
                graph.replay()
            np.testing.assert_array_equal(sim.worlds[i].positions(), positions[first[i]])
        del graph
        snapshot = Saved(device_buffers([sim, *[vars(lp) for lp in solvers],
                                             *[vars(lp.simplex) for lp in solvers]]))
        if velocity:
            front, = solvers[0].simplex.frontend
            repair = front  # Both phases use this world’s cooperative grid.
        else:
            front, repair = solvers[0].simplex.frontend
        configs = [("serial", front, repair)] if worlds > 1 and not full_trajectory else []
        grids = [(front, repair), (8, 12), (4, 4)]
        if full_trajectory:
            grids = [(front, repair), (8, 12), (front, 12)] if worlds > 1 else [(front, repair)]
        elif worlds > 1:
            grids.extend([(8, repair), (front, 12), (4, 6)])
        if velocity:
            grids = [(b,b) for b in (front,min(8,front),min(4,front))]
        configs.extend(("concurrent", f, r) for f, r in dict.fromkeys(
            (min(front, f), min(repair, r)) for f, r in grids))
        graphs = []
        for scheduler, f, r in configs:
            sim.batch_execution = scheduler
            for lp in solvers:
                if velocity:
                    lp.frontend_blocks.value = f
                else:
                    lp.simplex.frontend = (f,r)
            graph = sc.gpu.Graph()
            with graph.capture():
                sim._advance()
            graphs.append(graph)
        root = sc.gpu.current_stream().cuda_stream
        start,end = [checked(cuda.cudaEventCreate()) for _ in range(2)]
        samples = [[] for _ in configs]
        for rep in range(5):
            for k in (range(len(configs)) if rep%2==0 else reversed(range(len(configs)))):
                snapshot.restore()
                checked(cuda.cudaEventRecord(start, root))
                for _ in range(frames):
                    graphs[k].replay()
                checked(cuda.cudaEventRecord(end, root))
                checked(cuda.cudaEventSynchronize(end))
                t = float(checked(cuda.cudaEventElapsedTime(start, end)))/frames
                if rep:
                    samples[k].append(t)
                for i, (world, solver, lp) in enumerate(zip(sim.worlds,sim.solvers,solvers)):
                    np.testing.assert_array_equal(world.positions(), positions[first[i]+frames])
                    assert solver.integration.status.numpy()[0,2]==0 and lp.simplex.stats.numpy()[0]==0
        # Check each intermediate frame on the same graphs outside the timed samples.
        for graph in graphs:
            snapshot.restore()
            for step in range(1, frames+1):
                graph.replay()
                for i, world in enumerate(sim.worlds):
                    np.testing.assert_array_equal(world.positions(), positions[first[i]+step])
        for e in (start,end):
            checked(cuda.cudaEventDestroy(e))
        result = dict(library=str(library), worlds=worlds, first_frames=first, frames_per_run=frames,
                      positions_checked_each_frame=True, samples=[dict(scheduler=k, frontend=f, repair=r, batch_frame_ms=a,
                                    world_steps_s=1000*worlds/np.median(a))
                               for (k,f,r),a in zip(configs,samples)])
        (out/"throughput.json").write_text(json.dumps(result, indent=2))
