"""CPU oracle for DAT guard and coverage publication, including tile tails."""
from pathlib import Path
import sys

import numpy as np
from cuda.bindings import driver as cuda

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


def main():
    worlds, n, groups = 4, 273, 259
    blocks, slack = (n + 255) // 256, 0.25
    header = max(v for v in vars(Field).values() if isinstance(v, int)) + 1
    arrays = {
        'body_anchor': np.zeros((worlds, 1, 12), np.float32),
        'body_motion': np.zeros((worlds, 1, 12), np.float32),
        'anchor': np.zeros((worlds, n, 3), np.float32),
        'cache_motion': np.full((worlds, n), 7, np.float32),
        'control': np.tile(np.array([0, 11, 1, 6, 9, 8], np.int32), (worlds, 1)),
        'coverage': np.zeros((worlds, n, 5), np.float32),
        'partial': np.full((worlds, blocks, 2), -1, np.int32),
        'saved': np.zeros((worlds, 14), np.float32),
        'delta': np.zeros((worlds, n, 10), np.float32),
        'motion': np.full((worlds, n), 8, np.float32),
        'dirty': np.full((worlds, n), 9, np.int32),
        'displacement': np.zeros((worlds, n, 3), np.float32),
        'integers': np.zeros((worlds, header + n), np.int32),
        'positions': np.zeros((worlds, n, 3), np.float32),
        'scalars': np.zeros((worlds, 8), np.float32),
        'settings': np.zeros((worlds, 14), np.float32),
        'counts': np.full((worlds, groups), 5, np.int32),
        'mask': np.full((worlds, 32), 37, np.int32),
        'history': np.tile(np.array([10, 4, 3, 2], np.int32), (worlds, 1)),
        'status': np.tile(np.array([5, 6, 0], np.int32), (worlds, 1)),
    }
    arrays['positions'][1, [0, 127, 128, 255, 256, 272], 0] = 0.5
    arrays['settings'][2, 13] = 1  # Force due to a setting change, not force flag.
    arrays['integers'][3, Field.collision_vertex_mask] = header
    arrays['integers'][3, header:header+n:2] = 1
    arrays['positions'][3, :, 1] = 0.5
    arrays['integers'][:, Field.dat_vertex_count] = 9
    expected = {key: value.copy() for key, value in arrays.items()}
    for w in range(worlds):
        forced = int(not np.array_equal(arrays['settings'][w], arrays['saved'][w]))
        for v in range(n):
            enabled = w != 3 or v % 2 == 0
            changed = int(enabled and (forced or np.any(np.abs(arrays['positions'][w, v]) > slack)))
            expected['dirty'][w, v] = changed
            if enabled:
                expected['motion'][w, v] = 0
                if changed:
                    expected['cache_motion'][w, v] = 0
                    expected['anchor'][w, v] = arrays['positions'][w, v]
        for block in range(blocks):
            expected['partial'][w, block] = [expected['dirty'][w, block*256:(block+1)*256].max(initial=0), forced]
        changed = int(expected['partial'][w, :, 0].max())
        expected['control'][w, 0] = changed
        expected['control'][w, 5] = forced
        if forced:
            expected['saved'][w] = arrays['settings'][w]
        if changed:
            expected['control'][w, 4] = 0 if forced else arrays['control'][w, 1]
            expected['control'][w, 1:3] = [0, 1]
            expected['control'][w, 3] += 1
            expected['counts'][w] = 0
            for word in range(32):
                bits = 0
                for lane in range(32):
                    bucket = 32 * word + lane
                    lo, hi = (bucket * n + 1023) // 1024, ((bucket + 1) * n + 1023) // 1024
                    if expected['dirty'][w, lo:hi].any():
                        bits |= 1 << lane
                expected['mask'][w, word] = np.array(bits, np.uint32).view(np.int32)
        expected['status'][w, :2] = 0
        expected['history'][w, 0] += 1
        expected['history'][w, 2:4] = 0
        expected['integers'][w, Field.dat_vertex_count] = 0

    guard_names = ('body_anchor', 'body_motion', 'anchor', 'cache_motion', 'control', 'coverage', 'partial', 'saved', 'delta', 'motion', 'dirty', 'displacement', 'integers', 'positions', 'scalars', 'settings')
    guard_dims = (2, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 1, 1)
    publish_names = ('counts', 'mask', 'control', 'partial', 'saved', 'dirty', 'history', 'integers', 'settings', 'status')
    publish_dims = (1, 1, 1, 2, 1, 1, 1, 1, 1, 1)
    kernels = programs().contact.dat_search
    outputs = ('anchor', 'cache_motion', 'control', 'coverage', 'partial', 'saved', 'delta', 'motion', 'dirty', 'integers', 'counts', 'mask', 'history', 'status')
    for mode in ('direct', 'graph'):
        tensors = {name: gpu.tensor(value) for name, value in arrays.items()}
        def calls():
            stream = cuda.CUstream(gpu.current_stream().cuda_stream)
            kernels.dat_guard_tiles(256, False, False)(*(tensors[k].as_cute(d) for k, d in zip(guard_names, guard_dims)), slack, 0, 0, stream)
            kernels.coverage_publish(*(tensors[k].as_cute(d) for k, d in zip(publish_names, publish_dims)), 0, 1, stream)
        if mode == 'direct':
            calls()
        else:
            graph = gpu.Graph()
            with graph.capture():
                calls()
            graph.replay()
        gpu.synchronize()
        for name in outputs:
            np.testing.assert_array_equal(tensors[name].numpy(), expected[name], err_msg=f'{mode}: {name}')
    print('PASS DAT guard and coverage direct/graph CPU oracle', flush=True)


if __name__ == '__main__':
    main()
