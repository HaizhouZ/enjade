"""Time both rigid formulations on each DAT input of a decomposed sandwich trajectory."""
import json

import numpy as np
from cuda.bindings import runtime as cuda
from prediction_time import checked
from run import fr


class PairedMeshTiming:
    def __init__(self, comparison, velocity, candidate_count, verify_factors):
        self.comparison = comparison
        self.verify_factors = verify_factors
        self.candidate_count = candidate_count
        self.velocity = velocity
        self.samples = []
        self.shape = []
        self.graphs = []
        self.events = [checked(cuda.cudaEventCreate()) for _ in range(5)]

        def stamp(index):
            checked(cuda.cudaEventRecordWithFlags(self.events[index], fr.gpu.current_stream().cuda_stream, cuda.cudaEventRecordExternal))

        for order in ((comparison, velocity), (velocity, comparison)):
            graph = fr.gpu.Graph()
            with graph.capture():
                stamp(0)
                for i, lp in enumerate(order):
                    solve = lp.simplex.solve

                    def timed_simplex():
                        stamp(2*i + 1)
                        solve()

                    lp.simplex.solve = timed_simplex
                    try:
                        lp.solve()
                    finally:
                        lp.simplex.solve = solve
                    stamp(2*i + 2)
            self.graphs.append(graph)

    def solve(self):
        reverse = len(self.samples) % 2
        self.graphs[reverse].replay()
        checked(cuda.cudaEventSynchronize(self.events[-1]))
        elapsed = [checked(cuda.cudaEventElapsedTime(a, b))
                   for a, b in zip(self.events, self.events[1:])]
        self.samples.append(elapsed[2:] + elapsed[:2] if reverse else elapsed)
        if self.verify_factors:
            previous = self.comparison.alpha.numpy()
            current = self.velocity.alpha.numpy()
            np.testing.assert_array_equal(previous.view("u1"), current.view("u1"))
        work = self.velocity.simplex.buffers[0][:5].numpy()
        self.shape.append([int(self.velocity.selected_count.item()), int(work[0]), int(work[1]),
                           int(self.candidate_count.item())])

    def finish(self, out, frames):
        stats = self.comparison.simplex.stats.numpy().tolist()
        if stats[0] or stats[3] != 21 * frames or len(self.samples) != 21 * frames:
            raise RuntimeError(f"Paired sandwich replay failed: {stats}")
        calls = np.array(self.samples).reshape(frames, 21, 4)
        label = "previous_velocity" if self.verify_factors else "scalar"
        data = dict(columns=[label + "_prepare", label + "_simplex", "velocity_prepare", "velocity_simplex"],
                    factor_bytes_checked=len(self.samples) if self.verify_factors else 0,
                    mean_per_frame_ms=calls.sum(axis=1).mean(axis=0).tolist(),
                    comparison_stats=stats, calls_ms=calls.tolist(), shape_columns=["pairs", "columns", "pivots", "input_pairs"],
                    shapes=np.array(self.shape).reshape(frames, 21, 4).tolist())
        (out / "paired-dat.json").write_text(json.dumps(data))
        for event in self.events:
            checked(cuda.cudaEventDestroy(event))
