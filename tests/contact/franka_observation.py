"""Read-only GPU snapshots of finger/cloth rows; never modifies solver state."""
import numpy as np
import warp as wp
from vertex_lab.common import runtime as gpu
from observation import DeviceSeries
from support_observation import tensor_view


@wp.kernel
def gather(status: wp.array(dtype=int), rows: wp.array(dtype=int),
           inputs: wp.array2d(dtype=float), ids: wp.array2d(dtype=int),
           state: wp.array2d(dtype=float), data: wp.array2d(dtype=float),
           sn: wp.array(dtype=float), st: wp.array2d(dtype=float),
           body: wp.array(dtype=int), counts: wp.array(dtype=int),
           values: wp.array3d(dtype=float), sample: int, limit: int):
    r = wp.tid()
    if r >= status[1]:
        return
    slot = rows[r]
    if slot < 0:
        return
    soft = bool(False)
    finger = bool(False)
    for c in range(4):
        v = ids[slot, c]
        if v >= 0 and inputs[slot, 4+c] != 0.0:
            if body[v] < 0:
                soft = True
            if body[v] == 8 or body[v] == 9:
                finger = True
    if not soft or not finger:
        return
    j = wp.atomic_add(counts, sample, 1)
    if j >= limit:
        return
    values[sample, j, 0] = float(slot)
    for c in range(4):
        values[sample, j, 1+c] = float(ids[slot, c])
        values[sample, j, 5+c] = inputs[slot, 4+c]
    for c in range(8):
        values[sample, j, 9+c] = state[slot, c]
    for c in range(16):
        values[sample, j, 17+c] = data[c, slot]
    for c in range(12):
        values[sample, j, 33+c] = inputs[slot, 8+c]
    values[sample, j, 45] = sn[slot]
    for c in range(2):
        values[sample, j, 46+c] = st[slot, c]


class FrankaObservation:
    def __init__(self, solver, model, begin=240, end=370, ground=False):
        self.begin, self.end = begin, end
        self.outer, self.sample = 0, 0
        self.labels = []
        total = (end-begin+1)*5*2
        self.limit = 256
        self.values = wp.empty((total, self.limit, 48), dtype=float, device='cuda:0')
        self.counts = wp.zeros(total, dtype=int, device='cuda:0')
        h = solver.contact.history
        # DAT resets the publication count after recovery. Keep the prepared
        # row list for observing those same rows after acceptance.
        self.saved_status = gpu.empty(solver.integration.status[0].shape, dtype='int32')
        self.saved_rows = gpu.empty(h.rows[0].shape, dtype='int32')
        self.status_source, self.rows_source = solver.integration.status[0], h.rows[0]
        self.body = wp.array(np.asarray(model.data.vertex_body, dtype=np.int32), device='cuda:0')
        self.inputs = [tensor_view(self.saved_status, wp.int32),
            tensor_view(self.saved_rows, wp.int32), tensor_view(solver.contact.inputs[0], wp.float32),
            tensor_view(solver.contact.inputs[0].view('int32'), wp.int32),
            tensor_view(h.state[0], wp.float32), tensor_view(h.data[0], wp.float32),
            tensor_view(solver.contact.compliance[0], wp.float32),
            tensor_view(solver.contact.tangent_compliance[0], wp.float32), self.body]
        self.capacity = h.rows.shape[1]
        self.stream = wp.Stream(device='cuda:0', cuda_stream=gpu.current_stream().cuda_stream)
        self.sources = dict(trial=solver.integration.trial[0], anchor=solver.integration.anchor[0],
                            body_trial=solver.body_transition.data.trial[0],
                            linesearch=solver.linesearch.stats)
        if ground:
            p=solver.plane.data
            n=model.soft_vertex_count
            self.sources.update(plane_state=p.state[:,:n,:,0],
                plane_active=p.active[:,:n,0],plane_compliance=p.compliance[:,:n,0],
                plane_depth=p.depth[:,:n,0],plane_table=p.table[0])
        self.series = {k: DeviceSeries(v, total) for k,v in self.sources.items()}
        wp.load_module(module=__name__, device='cuda:0')
        prepare, finish = solver.prepare_outer, solver.finish_outer
        def observed_prepare(first):
            prepare(first)
            self.outer += 1
            self.capture('prepared')
        def observed_finish():
            finish()
            self.capture('accepted')
        solver.prepare_outer, solver.finish_outer = observed_prepare, observed_finish

    def capture(self, phase):
        frame = (self.outer-1)//5+1
        if not self.begin <= frame <= self.end:
            return
        if phase == 'prepared':
            self.saved_status.copy_(self.status_source)
            self.saved_rows.copy_(self.rows_source)
        with wp.ScopedStream(self.stream):
            wp.launch(gather, self.capacity, inputs=[*self.inputs, self.counts, self.values,
                                                    self.sample, self.limit])
        for key, source in self.sources.items():
            self.series[key].append(source)
        self.labels.append((frame, (self.outer-1)%5+1, phase))
        self.sample += 1

    def export(self, path):
        counts = self.counts.numpy()[:self.sample]
        assert counts.max(initial=0) <= self.limit, 'Observation overflow; no rows may be dropped'
        values = self.values.numpy()[:self.sample]
        # Do not serialize unused device memory.
        for i,n in enumerate(counts):
            values[i,n:] = 0
        np.savez_compressed(path, rows=values, counts=counts, labels=np.asarray(self.labels),
                            **{k:np.asarray(v) for k,v in self.series.items()})
