"""Current production adoption replay against frozen178 candidate evidence."""
import json, subprocess, sys, time
import numpy as np
from evidence import ROOT,digest,start_library_cache,finish_library_cache
SOURCE=ROOT/'results/contact-checks/production-update-001/current-fb-radius-178'


def batch(out):
    from run_production_update import write,verify
    assert not out.exists();out.mkdir(parents=True)
    jobs=[f'{kind}-{law}-load80' for kind in ('rigid','cloth') for law in ('fb','disabled')]
    jobs += ['rigid-fb-load25','cloth-fb-load25','rigid-fb-p4-load80','rigid-disabled-p4-load80']
    watched=[*sorted((ROOT/'src').rglob('*.py')),*sorted((ROOT/'tests/contact').glob('*.py')),ROOT/'tests/motosim/scenes.py',ROOT/'build/native/artifacts/manifest.json',ROOT/'build/native/pcg_artifacts/manifest.json']
    plan=dict(mode='fb-production',jobs=jobs,completed=[],rigid_comparison=True,
        clamp_pressure=True,pressure_factors={n:4 if '-p4-' in n else 1 for n in jobs},
        dt=1/120,frames=300,outer=5,inner=10,initial='target',joint_dat=False,full_VT_EE=True,
        intervention='Production default FB/no loaded decay;178 predictor radius now native. No candidate JIT override.',
        source_hashes={str(p.relative_to(ROOT)):digest(p) for p in watched})
    write(out/'batch.json',plan);owns=start_library_cache(out)
    try:
        for name in jobs:
            verify(plan);start=time.monotonic()
            with (out/(name+'.log')).open('w') as log:
                proc=subprocess.run([sys.executable,str(ROOT/'tests/contact/run_production_update.py'),'--controlled-clamp-case',name,'--output',str(out)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            plan['completed'].append(dict(name=name,returncode=proc.returncode,seconds=time.monotonic()-start));write(out/'batch.json',plan)
            assert proc.returncode==0,name
            if '-disabled-' in name:
                with np.load(out/name/'trajectory.npz') as a,np.load(out/name.replace('disabled','fb')/'trajectory.npz') as b:
                    equal={k:bool(np.array_equal(a[k],b[k])) for k in b.files}
                write(out/(name+'-control.json'),equal);assert all(equal.values()),equal
            print('FINISHED',name,flush=True)
    finally:
        if owns:finish_library_cache()
    verify(plan);report(out)


def report(out):
    from run_production_update import write
    from validation_report import STYLE
    from rigid_clamp import video
    plan=json.loads((out/'batch.json').read_text());rows=[];traces={}
    for name in plan['jobs']:
        p=out/name;pr=json.loads((p/'provenance.json').read_text())
        assert pr['status']=='complete' and not pr['changed_files']
        assert all(digest(p/k)==v for k,v in pr['outputs'].items())
        if 'disabled' in name:continue
        assert pr['diagnostic'] is None
        ref=SOURCE/name.replace('-fb-','-radius-')
        a=np.load(p/'trajectory.npz');b=np.load(ref/'trajectory.npz')
        eq={k:bool(np.array_equal(a[k],b[k])) for k in b.files}
        assert digest(p/'model.npz')==digest(ref/'model.npz')
        for k in ('mass','specimen_ids','target_x','frame_acceleration','applied_tangent_N'):assert eq[k]
        np.testing.assert_array_equal(a['q'][0],b['q'][0])
        q=a['q'].astype(float);ids=a['specimen_ids'];poses=a['poses'].astype(float)
        local=np.array([(qq[ids]-pp[0,:3])@np.linalg.inv(pp[0,3:].reshape(3,3).T).T for qq,pp in zip(q,poses)])
        upper=np.array([(qq[ids]-pp[1,:3])@np.linalg.inv(pp[1,3:].reshape(3,3).T).T for qq,pp in zip(q,poses)])
        lost=np.flatnonzero((np.arange(301)>=120)&((abs(local[:,:,:2]).max((1,2))>.025)|(abs(upper[:,:,:2]).max((1,2))>.025)))
        delta=local-local[120];center=np.einsum('fvi,v->fi',delta,a['mass'])/a['mass'].sum()*1000
        row=dict(name=name,exact178=all(eq.values()),equal_fields=eq,max_q_difference_mm=float(abs(q-b['q']).max()*1000),
            retreat140_mm=float(-center[140,0]),hold_drift160_220_mm=float(center[220,0]-center[160,0]),
            coverage_loss=int(lost[0]) if len(lost) else None)
        rows.append(row);traces[name]=dict(q=q,ids=ids)
    write(out/'summary.json',rows)
    table='<table><tr><th>生产场景</th><th>与178候选逐位一致</th><th>140帧退移/mm</th><th>保持段漂移/mm</th><th>滑出帧</th></tr>'
    for r in rows:table+='<tr>'+''.join('<td>'+str(r[k])+'</td>' for k in ('name','exact178','retreat140_mm','hold_drift160_220_mm','coverage_loss'))+'</tr>'
    table+='</table>'
    if not (out/'production.mp4').exists():video(out,traces,80,['rigid-fb-load80','cloth-fb-load80'],'production.mp4')
    (out/'index.html').write_text(STYLE+'<meta charset="utf-8"><h1>FB默认生产接入</h1><p>FB、无承载decay默认；本轮法向预测圆盘已进入共享生产响应。AL仍显式可选。8条300帧，5×10完整VT/EE；生产组无实验内核覆盖。三个disabled控制逐位一致。下表对比178已验证候选，保留漂移事实，不宣称Franka或全场景验收。</p>'+table+'<video controls src="production.mp4"></video><p>上刚体，下布；实际尺度。</p><p><a href="summary.json">逐项数值</a> · <a href="batch.json">源码/AOT/设置</a> · <a href="../current-fb-radius-178/index.html">178原对照</a></p>')
    print(json.dumps(rows,indent=2),flush=True)
