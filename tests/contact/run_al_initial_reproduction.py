"""Target-only historical Vertex AL tangent diagnostic; no production edits."""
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
import vertex_lab.solver.coupled_contact as contact
from evidence import ExperimentRecord

ARCHIVE = Path(__file__).resolve().parent/'fixtures/al-fb-reference.zip'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    variants=parser.add_mutually_exclusive_group()
    variants.add_argument('--continuous-gap', action='store_true')
    variants.add_argument('--fb-normal', action='store_true')
    variants.add_argument('--fb-continuous-gap', action='store_true')
    variants.add_argument('--fb-internal-normal', action='store_true')
    variants.add_argument('--fb-radial-tangent', action='store_true')
    variants.add_argument('--fb-full-state', action='store_true')
    variants.add_argument('--fb-reproduce', action='store_true')
    variants.add_argument('--al-zero-births', action='store_true')
    variants.add_argument('--native-minmap', action='store_true')
    variants.add_argument('--normal-zero', action='store_true')
    variants.add_argument('--normal-stiffness', action='store_true')
    variants.add_argument('--factorial-case', type=int, choices=range(160))
    variants.add_argument('--controls-only', action='store_true')
    args = parser.parse_args()
    if args.factorial_case is not None:
        args.native_minmap = True
        args.normal_stiffness = True
    if args.fb_reproduce:
        args.fb_full_state = True
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results/contact-checks'):
        parser.error('Fresh contact-checks output required')
    out.mkdir(parents=True)
    stage = out/'reference'; stage.mkdir()
    sources = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for member, name in [('results/fb-native-lifecycle/native_stiffness.py','native_stiffness.py'),
                             ('results/fb-native-lifecycle/run.py','run.py')]:
            raw = archive.read(member); path = stage/name; path.write_bytes(raw)
            sources[member] = hashlib.sha256(raw).hexdigest()
    inputs=[ARCHIVE,stage/'run.py',stage/'native_stiffness.py']
    if args.native_minmap:
        with zipfile.ZipFile(ARCHIVE) as archive:
            (stage/'minmap.py').write_bytes(archive.read('results/fb-native-lifecycle/minmap.py'))
        inputs.append(stage/'minmap.py')
    if args.al_zero_births or args.normal_zero or args.normal_stiffness:
        original=(stage/'native_stiffness.py').read_text()
        marker='        f, h = response(q, kn, kt, True)\n'
        assert original.count(marker)==1
        seed='''        keys = [(0, int(a), int(b)) for a, b in history.keys.numpy()[0][:, slots].T]
        keys += [(1, int(a), int(b)) for a, b in pairs]
        previous = current.get('al_keys', set()) if len(records) % 5 else set()
        born = np.asarray([key not in previous for key in keys], dtype=bool)
        rec['zero_seed_rows'] = int(born.sum())
        rec['zero_seed_change_N'] = float(abs(state[born, :3]).max(initial=0))
        state[born, :3] = 0
        current['al_keys'] = set(keys)
'''
        (stage/'al_zero.py').write_text(original.replace(marker,seed+marker));inputs.append(stage/'al_zero.py')
    if args.continuous_gap:
        original=(stage/'native_stiffness.py').read_text()
        expression='np.where(depth < 0, depth, depth-data[:, 14])'
        assert original.count(expression)==1
        adapted=original.replace(expression,'(depth-data[:, 14])')
        (stage/'continuous_gap.py').write_text(adapted);inputs.append(stage/'continuous_gap.py')
        depth=np.array([-2e-6,0,2e-6],np.float32);offset=np.float32(1e-6)
        old=np.where(depth<0,depth,depth-offset);new=depth-offset
        assert np.array_equal(old[1:],new[1:])
        assert np.array_equal(np.where(depth<0,depth,depth-np.float32(0)),depth)
        assert np.allclose(old[0]-new[0],offset,rtol=0,atol=1e-12)
        (out/'expression-audit.json').write_text(json.dumps(dict(original=expression,replacement='depth-data[:, 14]',replacements=1,depth=depth.tolist(),conditional=old.tolist(),continuous=new.tolist()),indent=2))
    if args.fb_normal or args.fb_continuous_gap or args.fb_internal_normal or args.fb_radial_tangent or args.fb_full_state or args.native_minmap or args.normal_zero or args.normal_stiffness:
        original=(stage/'native_stiffness.py').read_text()
        marker='        f, h = response(q, kn, kt, True)\n'
        assert original.count(marker)==1
        insertion='''        assert np.all(data[:, 13] == 0), 'Normal-only test does not remove damping'
        normal = state[:, 4:7]
        depth = data[:, 15] - np.sum(normal*relative(q), axis=1)
        gap = np.zeros((len(rows), 3), np.float32)
        gap[:, 0] = -np.where(depth < 0, depth, depth-data[:, 14])
        dt = np.float32(.01)
        lam = np.zeros_like(gap)
        lam[:, 0] = np.sum(normal*state[:, :3], axis=1)/(dt*dt)
        scale = np.repeat(np.maximum(s, np.float32(1e-12))[:, None], 3, axis=1)
        omega, D, t = primal_contact_coefficients(gap, scale, lam, data[:, 12], dt)
        rf = (omega.ravel()*t/D).reshape(-1, 3)[:, 0]*state[:, 7]
        rh = (omega.ravel()**2/D).reshape(-1, 3)[:, 0]*state[:, 7]
        old_f, old_h = f.copy(), h.copy()
        f += normal*(rf-np.sum(normal*f, axis=1))[:, None]
        h += (rh-np.einsum('mi,mij,mj->m', normal, h, normal))[:, None, None]*normal[:, :, None]*normal[:, None, :]
        P = np.eye(3, dtype=np.float32)-normal[:, :, None]*normal[:, None, :]
        tf = float(abs(np.einsum('mij,mj->mi', P, f-old_f)).max(initial=0))
        th = float(abs(np.einsum('mij,mjk,mkl->mil', P, h-old_h, P)).max(initial=0))
        rec['tangent_force_change_N'], rec['tangent_curvature_change'] = tf, th
        assert tf <= 32*np.finfo(np.float32).eps*max(1, float(abs(f).max(initial=0)))
        assert th <= 32*np.finfo(np.float32).eps*max(1, float(abs(h).max(initial=0)))
        counts['fb_calls'] += 1
'''
        (stage/'fb_normal.py').write_text(original.replace(marker,marker+insertion));inputs.append(stage/'fb_normal.py')
        (out/'expression-audit.json').write_text(json.dumps(dict(insertion_after=marker,inserted=insertion,insertions=1),indent=2))
        if args.fb_internal_normal or args.fb_radial_tangent or args.fb_full_state or args.native_minmap or args.normal_zero or args.normal_stiffness:
            before='        scale = np.repeat(np.maximum(s, np.float32(1e-12))[:, None], 3, axis=1)\n'
            carry='''        keys = [(0, int(a), int(b)) for a, b in history.keys.numpy()[0][:, slots].T]
        keys += [(1, int(a), int(b)) for a, b in pairs]
        previous = current.get('normal_internal', {}) if len(records) % 5 else {}
        physical_seed = lam[:, 0].copy()
        carried = 0
        for i, key in enumerate(keys):
            if key in previous:
                lam[i, 0] = previous[key]
                carried += 1
        rec['normal_internal_carried'] = carried
        rec['normal_seed_difference_N'] = float(abs(lam[:, 0]-physical_seed).max(initial=0)*dt*dt)
        current['normal_keys'] = keys
'''
            assert insertion.count(before)==1
            changed=insertion.replace(before,carry+before)
            changed += "        current['normal_omega'] = omega[:, 0].copy()\n"
            adapted=original.replace(marker,marker+changed)
            ending='    records.append(rec)\n'
            assert adapted.count(ending)==1
            publish='''    if args.mode in ('reconstructed', 'normal', 'shared'):
        internal = np.zeros_like(fn)
        w = current['normal_omega']
        np.divide(fn, np.float32(.01)*np.float32(.01)*w, out=internal, where=w != 0)
        assert np.isfinite(internal).all()
        current['normal_internal'] = dict(zip(current['normal_keys'], internal))
'''
            adapted=adapted.replace(ending,publish+ending)
            (stage/'fb_internal.py').write_text(adapted);inputs.append(stage/'fb_internal.py')
            if args.normal_zero or args.normal_stiffness:
                assert adapted.count(marker)==1
                zero_source=adapted.replace(marker,seed+marker)
                (stage/'fb_normal_zero.py').write_text(zero_source);inputs.append(stage/'fb_normal_zero.py')
                if args.normal_stiffness:
                    pivot='        old_f, old_h = f.copy(), h.copy()\n'
                    assert zero_source.count(pivot)==1
                    stiffness_only='''        candidate_K = (omega.ravel()**2/D).reshape(-1, 3)[:, 0]
        al_normal = np.maximum(np.float32(0), np.sum(normal*state[:, :3], axis=1)-candidate_K*gap[:, 0])
        al_force = al_normal*state[:, 7]
        al_curvature = np.where(al_normal > 0, candidate_K, np.float32(0))*state[:, 7]
        rec['normal_intercept_change_N'] = float(abs(al_force-rf).max(initial=0))
        rec['normal_branch_difference_rows'] = int(np.count_nonzero((al_curvature > 0) != (rh > 0)))
        rec['positive_candidate_stiffness_rows'] = int(np.count_nonzero(candidate_K > 0))
        rf, rh = al_force, al_curvature
'''
                    (stage/'al_fb_stiffness.py').write_text(zero_source.replace(pivot,stiffness_only+pivot));inputs.append(stage/'al_fb_stiffness.py')
            if args.fb_radial_tangent or args.fb_full_state or args.native_minmap:
                radial='''        normal_lam = lam[:, 0].copy()
        tangent = np.cross(normal, np.eye(3, dtype=np.float32)[np.argmin(abs(normal), axis=1)])
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        frame = np.stack((normal, tangent, np.cross(normal, tangent)), axis=1)
        local_J = np.einsum('mab,mbi->mai', frame, J)
        tangent_scale = np.maximum(np.einsum('mai,i,mai->ma', local_J, inv, local_J), np.float32(1e-12))
        local_gap = np.einsum('mab,mb->ma', frame, relative(q)-data[:, :3])
        local_gap[:, 0] = gap[:, 0]
        local_lam = np.einsum('mab,mb->ma', frame, state[:, :3])/(dt*dt)
        local_lam[:, 0] = normal_lam
        tw, td, tt = primal_contact_coefficients(local_gap, tangent_scale, local_lam, data[:, 12], dt)
        tf = (tw.ravel()*tt/td).reshape(-1, 3)[:, 1:]*state[:, 7, None]
        th = (tw.ravel()**2/td).reshape(-1, 3)[:, 1:]*state[:, 7, None]
        nf = np.einsum('mi,mi->m', normal, f)
        nh = np.einsum('mi,mij,mj->m', normal, h, normal)
        f = normal*nf[:, None]+np.einsum('mai,ma->mi', frame[:, 1:], tf)
        h = nh[:, None, None]*normal[:, :, None]*normal[:, None, :]+np.einsum('mai,ma,maj->mij', frame[:, 1:], th, frame[:, 1:])
        ferr = float(abs(np.einsum('mi,mi->m', normal, f)-nf).max(initial=0))
        herr = float(abs(np.einsum('mi,mij,mj->m', normal, h, normal)-nh).max(initial=0))
        assert ferr <= 32*np.finfo(np.float32).eps*max(1, float(abs(f).max(initial=0)))
        assert herr <= 32*np.finfo(np.float32).eps*max(1, float(abs(h).max(initial=0)))
        rec['normal_force_change_N'], rec['normal_curvature_change'] = ferr, herr
        counts['fb_calls'] += 1
'''
                at="        current['normal_omega'] = omega[:, 0].copy()\n"
                assert adapted.count(at)==1
                radial_source=adapted.replace(at,at+radial)
                radial_source=radial_source.replace('tangent_assembly=args.tangent','tangent_assembly="radial-FB"')
                radial_source=radial_source.replace("'Coulomb disk; tangent assembly='+args.tangent", "'Coulomb disk; tangent assembly=radial-FB'")
                (stage/'fb_radial.py').write_text(radial_source);inputs.append(stage/'fb_radial.py')
                if args.fb_full_state or args.native_minmap:
                    point='        tw, td, tt = primal_contact_coefficients(local_gap, tangent_scale, local_lam, data[:, 12], dt)\n'
                    carry_tangent='''        previous_tangent = current.get('tangent_internal', {}) if len(records) % 5 else {}
        tangent_seed = local_lam[:, 1:].copy()
        carried_tangent = 0
        for i, key in enumerate(current['normal_keys']):
            if key in previous_tangent:
                local_lam[i, 1:] = frame[i, 1:]@previous_tangent[key]
                carried_tangent += 1
        rec['tangent_internal_carried'] = carried_tangent
        rec['tangent_seed_difference_N'] = float(abs(local_lam[:, 1:]-tangent_seed).max(initial=0)*dt*dt)
        current['tangent_frame'] = frame.copy()
'''
                    assert radial_source.count(point)==1
                    carried=radial_source.replace(point,carry_tangent+point+"        current['tangent_omega'] = tw[:, 1:].copy()\n")
                    tangent_publish='''    if args.mode in ('reconstructed', 'normal', 'shared'):
        basis = current['tangent_frame'][:, 1:]
        physical_tangent = np.einsum('mai,mi->ma', basis, force)
        tangent_internal = np.zeros_like(physical_tangent)
        tw = current['tangent_omega']
        np.divide(physical_tangent, np.float32(.01)*np.float32(.01)*tw, out=tangent_internal, where=tw != 0)
        assert np.isfinite(tangent_internal).all()
        world_tangent = np.einsum('mai,ma->mi', basis, tangent_internal)
        current['tangent_internal'] = dict(zip(current['normal_keys'], world_tangent))
'''
                    carried=carried.replace(ending,tangent_publish+ending)
                    (stage/'fb_carried.py').write_text(carried);inputs.append(stage/'fb_carried.py')
                    normal_seed='        lam[:, 0] = np.sum(normal*state[:, :3], axis=1)/(dt*dt)'
                    tangent_seed="        local_lam = np.einsum('mab,mb->ma', frame, state[:, :3])/(dt*dt)"
                    assert carried.count(normal_seed)==carried.count(tangent_seed)==1
                    zero=carried.replace(normal_seed,'        lam[:, 0] = 0').replace(tangent_seed,'        local_lam = np.zeros_like(local_gap)')
                    (stage/'fb_zero.py').write_text(zero);inputs.append(stage/'fb_zero.py')
                    if args.native_minmap:
                        header='from vertex_lab.solver.coupled_contact import CoupledContactSolve, primal_contact_coefficients\n'
                        assert zero.count(header)==1
                        select='''import vertex_lab.solver.coupled_contact as contact
from minmap import normal_minmap, check
original_fb = contact.fb_at_state
check(original_fb)
def minmap_at_state(gap, scale, multipliers, friction, dt):
    return normal_minmap(gap, scale, multipliers, friction, dt, original_fb)
contact.fb_at_state = minmap_at_state
'''
                        changed=zero.replace(header,header+select)
                        changed=changed.replace("normal_stiffness='local-scale' if args.mode == 'normal' else args.mode", "normal_stiffness='min-map'")
                        (stage/'fb_minmap.py').write_text(changed);inputs.append(stage/'fb_minmap.py')
        if args.fb_continuous_gap:
            expression='gap[:, 0] = -np.where(depth < 0, depth, depth-data[:, 14])'
            assert insertion.count(expression)==1
            changed=insertion.replace(expression,'gap[:, 0] = data[:, 14]-depth')
            (stage/'fb_continuous.py').write_text(original.replace(marker,marker+changed));inputs.append(stage/'fb_continuous.py')
    if args.fb_reproduce:
        for name, expected_hash in (('fb_zero.py','6a0cdefed41140608a2a86593b0ef15878bbfb73181b8ee72485fb6ebb4d609f'),('run.py','073ea2954d23d7e6fb945ba491486ab323c1fa4a18b0088a485f448059437908')):
            if hashlib.sha256((stage/name).read_bytes()).hexdigest() != expected_hash:
                raise RuntimeError('Standalone reproduction core differs from verified source: '+name)
    factor = None
    if args.factorial_case is not None:
        from contact_factorial import CASES, build
        factor = CASES[args.factorial_case]
        inputs += [build(stage, args.factorial_case), stage/'factors.json']
    sys.path.insert(0, str(stage))
    original_simulation = runtime.Simulation
    original_inv = np.linalg.inv
    original_fb = contact.fb_at_state
    original_argv = sys.argv.copy()
    summaries = []; expected = None; repeats = {}
    with ExperimentRecord(out, inputs) as record:
        record.data.update(reference_archive=str(ARCHIVE), archived_sources=sources, experiment='Target-only normal FB substitution; conditional vs continuous gap' if args.fb_continuous_gap else 'Target-only Vertex AL; normal FB substitution with native AL tangent' if args.fb_normal else 'Target-only Vertex AL linear recovery + diagonal scale; conditional vs continuous gap' if args.continuous_gap else 'Target-only Vertex AL linear recovery + diagonal scale; AL vs radial tangent',
                           arithmetic_adapter='single-precision sgetrf/sgetri block inverses')
        record.write()
        jobs=[('baseline','al','original'),('shadow','al','original')]
        if args.factorial_case is not None:
            from dataclasses import asdict
            record.data['factorial'] = dict(index=args.factorial_case, **asdict(factor));record.write()
            jobs = [('baseline','al','original')] if factor.disabled else [('normal','al','factorial')]
        elif args.controls_only:
            pass
        elif args.fb_reproduce:
            record.data['experiment']='Single fresh-process native Vertex FB trajectory, pinned core, TARGET initial; no prior simulations';record.write()
            jobs = [('normal','al','fb_zero')]
        elif args.normal_stiffness:
            record.data['experiment']='Target-only: FB normal versus AL normal force with FB candidate stiffness, original AL tangent';record.write()
            jobs += [('normal','al','fb_normal_zero'),('normal','al','al_fb_stiffness'),('normal','al','al_fb_stiffness')]
        elif args.normal_zero:
            record.data['experiment']='Native zero-birth AL tangent fixed; original AL normal vs carried FB normal, target positions';record.write()
            jobs += [('normal','al','al_zero'),('normal','al','fb_normal_zero'),('normal','al','fb_normal_zero')]
        elif args.native_minmap:
            record.data['experiment']='Native full-state zero-contact-birth workflow: normal FB vs min-map only, target positions';record.write()
            jobs += [('normal','al','fb_zero'),('normal','al','fb_minmap'),('normal','al','fb_minmap')]
        elif args.al_zero_births:
            record.data['experiment']='Original AL/linear/diagonal with TARGET POSITION: zero prior force on newly seen keys only';record.write()
            jobs += [('normal','al','original'),('normal','al','al_zero'),('normal','al','al_zero')]
        elif args.fb_full_state:
            record.data['experiment']='TARGET POSITION fixed: radial physical tangent seeds vs carried tangent, then zero contact-variable births';record.write()
            jobs += [('normal','al','fb_radial'),('normal','al','fb_carried'),('normal','al','fb_carried'),('normal','al','fb_zero'),('normal','al','fb_zero')]
        elif args.fb_radial_tangent:
            record.data['experiment']='Target-only native normal carry fixed; AL vs radial tangential response';record.write()
            jobs += [('normal','al','fb_internal'),('normal','al','fb_radial'),('normal','al','fb_radial')]
        elif args.fb_internal_normal:
            record.data['experiment']='Target-only native normal FB: physical-history initialization vs carried internal normal variable';record.write()
            jobs += [('normal','al','fb_normal'),('normal','al','fb_internal'),('normal','al','fb_internal')]
        elif args.fb_continuous_gap:
            jobs += [('normal','al','fb_normal'),('normal','al','fb_continuous'),('normal','al','fb_continuous')]
        else:
            jobs += [('normal','al','original')]
            jobs += [('normal','al','continuous_gap' if args.continuous_gap else 'fb_normal')]*2 if args.continuous_gap or args.fb_normal else [('normal','radial','original')]*2
        for operation,tangent,variant in jobs:
            mode='target'
            label=variant.replace('_','-').removesuffix('-gap') if variant!='original' else tangent
            repetition = 1 + sum(item['variant'] == label and item['operation']=='normal' for item in summaries)
            tag = f'{label}-{repetition}' if operation=='normal' else operation
            script=stage/('native_stiffness.py' if variant=='original' else variant+'.py')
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
                    selected = state.trial.numpy().copy()
                    body_selected = body.trial.numpy().copy()
                    if not np.array_equal(selected, before) or np.max(abs(selected[0,:soft]-target[0,:soft]))>=1e-8:
                        raise RuntimeError('Initial trial differs from target')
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
            sys.argv = [str(script), operation, '--tag', str(out/tag), '--frames', '200', '--tangent', tangent, '--update', factor.recovery if factor else 'linear', '--bookkeeping', 'native']
            print('START', tag, flush=True)
            try:
                namespace = runpy.run_path(str(script), run_name='__main__')
                if factor and not factor.disabled:
                    assert namespace['FACTOR_CONFIG'] == asdict(factor)
                del namespace
            finally:
                runtime.Simulation = original_simulation
                np.linalg.inv = original_inv
                contact.fb_at_state = original_fb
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
            assert raw_summary['counts']['bulk_solves']==0
            expected_fb_calls = (2000 if factor.tangent == 'radial' else 1000) if factor and not factor.disabled else (2000 if variant in ('fb_radial','fb_carried','fb_zero','fb_minmap') else 1000 if tangent=='radial' or variant.startswith('fb_') or variant=='al_fb_stiffness' else 0)
            assert raw_summary['counts']['fb_calls'] == expected_fb_calls
            assert inversions == (123000 if operation=='normal' else 0)
            assert len(initial) == len(first_outer) == 200
            q=trajectory['q']; assert q.shape[0] == 201 and np.isfinite(q).all()
            z=q[:,:soft,2].astype(float);z-=z.mean(axis=1,keepdims=True)
            target_error=max(float(np.max(np.abs(row['before'][0,:soft]-row['target'][0,:soft]))) for row in initial)
            selected_error=max(float(np.max(np.abs(row['selected'][0,:soft]-row['target'][0,:soft]))) for row in initial)
            item=dict(tag=tag,variant=label,initialization=mode,tangent='radial-FB' if variant in ('fb_radial','fb_carried','fb_zero','fb_minmap') else tangent,operation=operation,frames=200,counts=raw_summary['counts'],
                      fp32_inverse_calls=inversions,default_initial_target_max_error_m=target_error,
                      selected_initial_target_max_difference_m=selected_error,
                      late_range_mm=float(np.ptp(z[-50:],axis=0).max()*1000),
                      late_second_difference_rms_mm=float(np.sqrt(np.mean(np.diff(z[-50:],n=2,axis=0)**2))*1000),
                      repeated_bitwise_equal=None,accepted=False)
            key=label if operation=='normal' else operation
            if operation=='shadow':
                assert all(np.array_equal(trajectory[k],repeats['baseline'][k]) for k in trajectory), 'Baseline/shadow mismatch'
            if key in repeats:
                item['repeated_bitwise_equal'] = all(np.array_equal(trajectory[k],repeats[key][k]) for k in trajectory)
                item['repeat_q_max_abs_difference_m'] = float(np.max(np.abs(trajectory['q']-repeats[key]['q'])))
            else: repeats[key]=trajectory
            if factor:
                item['tangent'] = factor.tangent
                item['factors'] = asdict(factor)
                item['factor_index'] = args.factorial_case
            mapped = [line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/build/native/' in line and '.so' in line]
            assert mapped and all(Path(name).resolve().is_relative_to(ROOT/'build/native') for name in mapped)
            record.data['mapped_native_libraries'] = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sorted(set(mapped))}
            record.write()
            summaries.append(item)
            (out/'metrics.json').write_text(json.dumps(summaries,indent=2)+'\n')
            print('RESULT', json.dumps(item), flush=True)
            gc.collect()


if __name__ == '__main__': main()
