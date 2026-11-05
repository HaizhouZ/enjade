"""Paired historical no-bulk PCG initialization diagnostic; no production edits."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
os.environ['VERTEX_NATIVE_DIR'] = str(ROOT/'build/native')
os.environ['VERTEX_KERNEL_LIBRARY'] = str(ROOT/'build/native/artifacts')
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tests/motosim')]
import numpy as np
from scipy.linalg.lapack import sgetrf, sgetri
from vertex_lab.solver import runtime
from vertex_lab.common.fields import Field
from evidence import ExperimentRecord

ARCHIVE = Path('/home/harper/Documents/vertex_lab_archive/20261103-contact-cleanup/historical-results.zip')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results/contact-checks'):
        parser.error('Fresh contact-checks output required')
    out.mkdir(parents=True)
    stage = out/'reference'; stage.mkdir()
    sources = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member, name in [('results/primal-no-bulk/run.py','run.py'),
                             ('results/vertex-primal-pcg/native_pcg.py','native_pcg.py')]:
            raw = archive.read(member); path = stage/name; path.write_bytes(raw)
            sources[member] = hashlib.sha256(raw).hexdigest()
    sys.path.insert(0, str(stage))
    original_simulation = runtime.Simulation
    original_inv = np.linalg.inv
    original_argv = sys.argv.copy()
    summaries = []; expected = None; repeats = {}
    with ExperimentRecord(out, [stage/'run.py',stage/'native_pcg.py']) as record:
        record.data.update(archived_sources=sources, experiment='no-bulk paired frame initialization',
                           arithmetic_adapter='single-precision sgetrf/sgetri block inverses')
        record.write()
        for mode in ('target', 'current', 'target', 'current'):
            repetition = 1 + sum(item['initialization'] == mode for item in summaries)
            tag = f'{mode}-{repetition}'
            initial = []; post_dat = []; first_outer = []
            inversions = 0
            soft = 0

            def inverse_fp32(matrix):
                nonlocal inversions
                if matrix.dtype != np.float32 or matrix.shape not in ((3,3),(6,6)):
                    raise RuntimeError('Unexpected inverse dtype/shape')
                lu, piv, info = sgetrf(np.array(matrix, dtype=np.float32, order='F', copy=True), overwrite_a=True)
                if info: raise RuntimeError(f'FP32 factorization failed: {info}')
                value, info = sgetri(lu, piv, overwrite_lu=True)
                if info or not np.isfinite(value).all(): raise RuntimeError('FP32 inversion failed')
                inversions += 1
                return value

            def construct(models, *positional, **keywords):
                nonlocal expected, soft
                model = models[0]; soft = model.soft_vertex_count
                path = out/'model.npz'
                if not path.exists(): model.save(path)
                simulation = original_simulation(models, *positional, **keywords)
                simulation.graph = None
                expected = record.case(tag, simulation, path, expected=expected)
                solver = simulation.solvers[0]
                accept = solver.accept
                prepare = solver.prepare_outer

                def observed_accept(reset):
                    if not reset:
                        return accept(reset)
                    state = solver.integration; body = solver.body_transition.data
                    integers = state.integers.numpy()[0]
                    begin = int(integers[Field.inertia])
                    target = state.scalars.numpy()[0,begin:begin+state.trial.numel()].reshape(state.trial.shape).copy()
                    before = state.trial.numpy().copy()
                    anchor = state.anchor.numpy().copy()
                    body_before = body.trial.numpy().copy()
                    committed = body.committed.numpy().copy()
                    if mode == 'current':
                        state.trial.copy_(state.anchor)
                        body.trial.copy_(body.committed)
                    selected = state.trial.numpy().copy()
                    body_selected = body.trial.numpy().copy()
                    if mode == 'current' and (not np.array_equal(selected, anchor) or not np.array_equal(body_selected, committed)):
                        raise RuntimeError('Current initial guess was not installed')
                    if mode == 'target' and not np.array_equal(selected, before):
                        raise RuntimeError('Target arm changed initialization')
                    initial.append(dict(before=before,selected=selected,anchor=anchor,target=target,
                                        body_before=body_before,body_selected=body_selected,body_committed=committed))
                    accept(reset)
                    post_dat.append(dict(trial=state.trial.numpy().copy(),anchor=state.anchor.numpy().copy()))
                    after_target = state.scalars.numpy()[0,begin:begin+state.trial.numel()].reshape(state.trial.shape)
                    if not np.array_equal(target, after_target):
                        raise RuntimeError('Inertial target changed during initialization')

                def observed_prepare(first):
                    prepare(first)
                    if first:
                        first_outer.append(dict(trial=solver.integration.trial.numpy().copy(),
                                                anchor=solver.integration.anchor.numpy().copy()))

                solver.accept = observed_accept
                solver.prepare_outer = observed_prepare
                return simulation

            runtime.Simulation = construct
            np.linalg.inv = inverse_fp32
            sys.argv = [str(stage/'run.py'), '--tag', str(out/tag), '--frames', '200']
            print('START', tag, flush=True)
            try:
                namespace = runpy.run_path(str(stage/'run.py'), run_name='__main__')
                del namespace
            finally:
                runtime.Simulation = original_simulation
                np.linalg.inv = original_inv
                sys.argv = original_argv
                arrays = {}
                for prefix, rows in [('initial',initial),('post_dat',post_dat),('first_outer',first_outer)]:
                    if rows:
                        arrays.update({prefix+'_'+key: np.asarray([row[key] for row in rows]) for key in rows[0]})
                np.savez_compressed(out/(tag+'-initial.npz'), **arrays)
            with np.load(out/(tag+'.npz')) as saved:
                trajectory = {key:saved[key].copy() for key in ('q','trial','anchor')}
            raw_summary = json.loads((out/(tag+'.json')).read_text())
            assert raw_summary['counts']['pcg'] == 1000
            assert all(raw_summary['counts'][key] == 0 for key in ('bulk_factor','bulk_solve','cr'))
            assert inversions == 123000 and len(initial) == len(first_outer) == 200
            q=trajectory['q']; assert q.shape[0] == 201 and np.isfinite(q).all()
            z=q[:,:soft,2].astype(float);z-=z.mean(axis=1,keepdims=True)
            target_error=max(float(np.max(np.abs(row['before'][0,:soft]-row['target'][0,:soft]))) for row in initial)
            selected_error=max(float(np.max(np.abs(row['selected'][0,:soft]-row['target'][0,:soft]))) for row in initial)
            item=dict(tag=tag,initialization=mode,frames=200,counts=raw_summary['counts'],
                      fp32_inverse_calls=inversions,default_initial_target_max_error_m=target_error,
                      selected_initial_target_max_difference_m=selected_error,
                      late_range_mm=float(np.ptp(z[-50:],axis=0).max()*1000),
                      late_second_difference_rms_mm=float(np.sqrt(np.mean(np.diff(z[-50:],n=2,axis=0)**2))*1000),
                      repeated_bitwise_equal=None,accepted=False)
            if mode in repeats:
                item['repeated_bitwise_equal'] = all(np.array_equal(trajectory[k],repeats[mode][k]) for k in trajectory)
                item['repeat_q_max_abs_difference_m'] = float(np.max(np.abs(trajectory['q']-repeats[mode]['q'])))
            else: repeats[mode]=trajectory
            summaries.append(item)
            (out/'metrics.json').write_text(json.dumps(summaries,indent=2)+'\n')
            print('RESULT', json.dumps(item), flush=True)
            gc.collect()


if __name__ == '__main__': main()
