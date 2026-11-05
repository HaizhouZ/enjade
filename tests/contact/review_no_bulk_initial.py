"""Read-only whole-trajectory review of the paired no-bulk experiment."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from render_depth import render


def intersect(vertices, half):
    separated=np.any((vertices.min(axis=1)>half)|(vertices.max(axis=1)<-half),axis=1)
    edges=np.roll(vertices,-1,axis=1)-vertices
    normal=np.cross(edges[:,0],edges[:,1])
    separated|=abs(np.einsum('mi,mi->m',normal,vertices[:,0]))>np.sum(abs(normal)*half,axis=1)
    for k in range(3):
        for axis in np.eye(3):
            a=np.cross(edges[:,k],axis);p=np.einsum('mki,mi->mk',vertices,a);r=np.sum(abs(a)*half,axis=1)
            separated|=(p.min(1)>r)|(p.max(1)<-r)
    return ~separated


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--al', action='store_true')
    parser.add_argument('--row-refresh', action='store_true')
    parser.add_argument('--native-history', action='store_true')
    parser.add_argument('--history-births', action='store_true')
    parser.add_argument('--al-tangent', action='store_true')
    parser.add_argument('--continuous-gap', action='store_true')
    parser.add_argument('--physical-clip', action='store_true')
    parser.add_argument('--minmap', action='store_true')
    parser.add_argument('--fb-normal', action='store_true')
    parser.add_argument('--fb-continuous-gap', action='store_true')
    parser.add_argument('--native-layout', action='store_true')
    parser.add_argument('--finish-buffers', action='store_true')
    parser.add_argument('--fb-internal-normal', action='store_true')
    parser.add_argument('--fb-radial-tangent', action='store_true')
    parser.add_argument('--fb-full-state', action='store_true')
    parser.add_argument('--al-zero-births', action='store_true')
    parser.add_argument('--native-minmap', action='store_true')
    parser.add_argument('--normal-zero', action='store_true')
    parser.add_argument('--normal-stiffness', action='store_true')
    args=parser.parse_args();root=args.root.resolve()
    provenance=json.loads((root/'provenance.json').read_text())
    assert provenance['status']=='complete' and not provenance['changed_files']
    for name,expected in provenance['outputs'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
    model=np.load(root/'model.npz');tri=model['surface_tri_indices'];soft=121
    cloth_tri=tri[np.all(tri<soft,axis=1)]
    edges=np.unique(np.sort(np.concatenate([cloth_tri[:,[0,1]],cloth_tri[:,[0,2]],cloth_tri[:,[1,2]]]),axis=1),axis=0)
    tags=('al-1','radial-1','radial-2') if args.al_tangent else ('history-control','births-1','births-2') if args.history_births else ('live-control','history-1','history-2') if args.native_history else ('retained','live-1','live-2') if args.row_refresh else ('target-1','current-1','target-2','current-2')
    if args.continuous_gap:tags=('al-1','continuous-1','continuous-2')
    if args.physical_clip:tags=('live-control','clipped-1','clipped-2')
    if args.minmap:tags=('fb-control','minmap-1','minmap-2')
    if args.fb_normal:tags=('al-1','fb-normal-1','fb-normal-2')
    if args.fb_continuous_gap:tags=('fb-normal-1','fb-continuous-1','fb-continuous-2')
    if args.native_layout:tags=('packed-control','native-1','native-2')
    if args.finish_buffers:tags=('finish-control','published-1','published-2')
    if args.fb_internal_normal:tags=('fb-normal-1','fb-internal-1','fb-internal-2')
    if args.fb_radial_tangent:tags=('fb-internal-1','fb-radial-1','fb-radial-2')
    if args.fb_full_state:tags=('fb-radial-1','fb-carried-1','fb-carried-2','fb-zero-1','fb-zero-2')
    if args.al_zero_births:tags=('al-1','al-zero-1','al-zero-2')
    if args.native_minmap:tags=('fb-zero-1','fb-minmap-1','fb-minmap-2')
    if args.normal_zero:tags=('al-zero-1','fb-normal-zero-1','fb-normal-zero-2')
    if args.normal_stiffness:tags=('fb-normal-zero-1','al-fb-stiffness-1','al-fb-stiffness-2')
    cases={name:{key:value.copy() for key,value in np.load(root/(name+'.npz')).items()} for name in tags}
    archive=Path('/home/harper/Documents/vertex_lab_archive/20261103-contact-cleanup/historical-results.zip')
    hashes={}
    with zipfile.ZipFile(archive) as z:
        al_reference=args.al or args.al_tangent or args.continuous_gap or args.fb_normal or args.fb_continuous_gap or args.fb_internal_normal or args.fb_radial_tangent or args.fb_full_state or args.al_zero_births or args.native_minmap or args.normal_zero or args.normal_stiffness
        pairs=[('historical','cross-al-linear'),('historical-repeat','cross-al-linear-repeat')] if al_reference else [('historical','native'),('historical-repeat','repeat')]
        prefix='results/fb-native-lifecycle/' if al_reference else 'results/primal-no-bulk/'
        for name,member in pairs:
            raw=z.read(prefix+member+'.npz')
            hashes[name]=hashlib.sha256(raw).hexdigest()
            cases[name]={key:value.copy() for key,value in np.load(io.BytesIO(raw)).items()}
    results={}
    for name,saved in cases.items():
        q=saved['q'].astype(float);rest=q[0]
        assert np.array_equal(saved['q'][0],cases[tags[0]]['q'][0]),name
        ratios=np.linalg.norm(q[:,edges[:,0]]-q[:,edges[:,1]],axis=2)/np.linalg.norm(rest[edges[:,0]]-rest[edges[:,1]],axis=1)
        z=q[-50:,:soft,2].copy();z-=z.mean(axis=1,keepdims=True)
        normal=np.cross(q[:,cloth_tri[:,1]]-q[:,cloth_tri[:,0]],q[:,cloth_tri[:,2]]-q[:,cloth_tri[:,0]])
        flips=np.einsum('fmi,mi->fm',normal,normal[0])<=0
        intersections=0;min_gap=np.inf;foot_min=soft
        for frame in q:
            for body,half in enumerate((np.array([.035,.035,.005]),np.array([.0125,.0125,.0075]))):
                ids=slice(soft+8*body,soft+8*(body+1));base=rest[ids]-rest[ids].mean(0)
                xyz=frame[ids];center=xyz.mean(0);u,_,vt=np.linalg.svd(base.T@(xyz-center));rotation=u@vt
                if np.linalg.det(rotation)<0:u[:,-1]*=-1;rotation=u@vt
                local=(frame[:soft]-center)@rotation.T
                intersections+=int(intersect(local[cloth_tri],half).sum())
                inside=np.all(abs(local[:,:2])<=half[:2],axis=1)
                if body==0 and inside.any():min_gap=min(min_gap,float((local[inside,2]-half[2]).min()))
                if body==1:foot_min=min(foot_min,int(inside.sum()))
        results[name]=dict(frames=len(q)-1,late_range_mm=float(np.ptp(z,axis=0).max()*1000),
             late_second_difference_rms_mm=float(np.sqrt(np.mean(np.diff(z,n=2,axis=0)**2))*1000),
             max_edge_ratio=float(ratios.max()),max_reversed_triangles=int(flips.sum(1).max()),
             triangle_box_intersections=intersections,min_lower_geometric_gap_mm=min_gap*1000,
             min_upper_footprint_vertices=foot_min,
             cloth_mean_z_start_end_mm=(q[[0,-1],:soft,2].mean(axis=1)*1000).tolist(),
             upper_body_center_z_start_end_mm=(q[[0,-1],soft+8:,2].mean(axis=1)*1000).tolist())
    (root/'motion-audit.json').write_text(json.dumps(dict(historical_input_hashes=hashes,cases=results,
        method='FP64 read-only analysis; triangle-box SAT at saved frame ends, not continuous collision certification'),indent=2)+'\n')
    center=np.array([0,0,.04]);eye=np.array([.8,-1.5,.9]);eye/=np.linalg.norm(eye)
    right=np.cross([0,0,1],eye);right/=np.linalg.norm(right);up=np.cross(eye,right)
    def project(points,_,__,width,height,zoom):
        x=points-center
        return np.c_[width/2+x@right*height/.105,height/2-x@up*height/.105],x@eye
    colors=np.array([[63,151,194],[190,121,72],[144,114,180]],float)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
    names=['historical','target-1','current-1'];titles=['Archived AL + linear + diagonal' if args.al else 'Archived no-bulk result','Reproduction: TARGET initial','Diagnostic: CURRENT initial']
    if args.row_refresh:
        names=['retained','live-1','live-2'];titles=['Target initial: retained rows','Target initial: LIVE rows','Target initial: LIVE repeat']
    if args.native_history:
        names=list(tags);titles=['Target: carried FB multipliers','Target: native force each outer','Target: native force repeat']
    if args.history_births:
        names=list(tags);titles=['Target: native force each outer','Target: native force on birth only','Target: birth-only repeat']
    if args.al_tangent:
        names=list(tags);titles=['Target: original AL tangent','Target: radial tangent','Target: radial repeat']
    if args.continuous_gap:
        names=list(tags);titles=['Target: conditional gap','Target: continuous gap','Target: continuous repeat']
    if args.physical_clip:
        names=list(tags);titles=['Target: original force output','Target: physical Coulomb projection','Target: projected repeat']
    if args.minmap:
        names=list(tags);titles=['Target: projected FB','Target: projected min-map','Target: min-map repeat']
    if args.fb_normal:
        names=list(tags);titles=['Target: original AL normal','Target: FB normal block only','Target: FB normal repeat']
    if args.fb_continuous_gap:
        names=list(tags);titles=['Target: FB normal / conditional gap','Target: FB normal / continuous gap','Target: continuous repeat']
    if args.native_layout:
        names=list(tags);titles=['Target: packed FB system','Target: original BSR-PCG','Target: original BSR-PCG repeat']
    if args.finish_buffers:
        names=list(tags);titles=['Target: existing FB finish','Target: publish force before finish','Target: publish-before repeat']
    if args.fb_internal_normal:
        names=list(tags);titles=['Target: physical normal history','Target: carried internal normal','Target: internal-normal repeat']
    if args.fb_radial_tangent:
        names=list(tags);titles=['Target: AL tangent','Target: radial tangent','Target: radial repeat']
    if args.fb_full_state:
        names=['fb-carried-1','fb-zero-1','fb-zero-2'];titles=['Target: history-force seeds','Target: zero force-variable seeds','Target: zero-seed repeat']
    if args.al_zero_births:
        names=list(tags);titles=['Target: original AL seeds','Target: AL zero-force seeds','Target: AL zero-seed repeat']
    if args.native_minmap:
        names=list(tags);titles=['Target: FB normal','Target: min-map normal','Target: min-map repeat']
    if args.normal_zero:
        names=list(tags);titles=['Target: AL normal / AL tangent','Target: FB normal / AL tangent','Target: FB normal repeat']
    if args.normal_stiffness:
        names=list(tags);titles=['Target: FB normal response','Target: AL force / FB stiffness','Target: AL force / FB stiffness repeat']
    process=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1500x520','-r','30','-i','-','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'comparison.mp4')],stdin=subprocess.PIPE)
    for frame in range(201):
        image=Image.new('RGB',(1500,520),'#152433');draw=ImageDraw.Draw(image)
        for k,name in enumerate(names):
            case=dict(q=cases[name]['q'],tri=tri,group=model['vertex_body']+1)
            image.paste(render(case,frame,project,colors,500,430),(k*500,40))
            draw.text((k*500+12,10),titles[k],font=font,fill='white')
        draw.text((15,479),f'Frame {frame} | {frame*.01:.2f} s | 10 ms / 5 outer / PCG10 | No bulk solves | Actual scale | 0.3x playback',font=font,fill='white')
        if frame in (0,11,20,50,170,200):image.save(root/f'frame{frame}.png')
        process.stdin.write(image.tobytes())
    process.stdin.close();assert process.wait()==0
    rows=''.join(f'<tr><td>{name}</td><td>{r["late_range_mm"]:.8f}</td><td>{r["late_second_difference_rms_mm"]:.8f}</td><td>{r["max_edge_ratio"]:.6f}</td><td>{r["triangle_box_intersections"]}</td></tr>' for name,r in results.items())
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><title>No-bulk reproduction</title><style>body{max-width:1500px;margin:30px auto;padding:0 20px;background:#f4efe5;color:#243743;font:17px/1.5 system-ui}video{width:100%}td,th{padding:10px;text-align:left;border-bottom:1px solid #ccc}table{width:100%;background:white}</style><h1>No-bulk primal PCG: controlled reproduction</h1><video src="comparison.mp4" controls loop muted playsinline></video><p>Archived trajectory on the left; fresh target and current-position initialization in the middle and right. All start from byte-identical positions. Current production AOT, unchanged contact formulation and budget in both fresh arms. Each arm was run twice. Local block inverses explicitly use FP32.</p><table><tr><th>Run</th><th>Late relative-height range (mm)</th><th>Second-difference RMS (mm)</th><th>Maximum edge/rest</th><th>Frame-end triangle/box intersections</th></tr>'''+rows+'''</table><p>Quietness is not exact complementarity or continuous collision certification. This reproduces the no-bulk experimental branch, not the separate AL/linear-recovery experiment or production integration. Initial-position control is diagnostic only.</p><p><a href="metrics.json">Run counts and initial-state verification</a> · <a href="motion-audit.json">Whole-trajectory audit</a> · <a href="provenance.json">Source and AOT provenance</a></p></html>'''
    if args.al:
        html=html.replace('No-bulk primal PCG: controlled reproduction','Vertex AL: linear recovery + diagonal scale').replace('No-bulk reproduction','Vertex AL reproduction').replace('This reproduces the no-bulk experimental branch, not the separate AL/linear-recovery experiment or production integration.', 'The AL experiment is quiet with current-position initialization; target runs do not reproduce the historical quietness. This is not production acceptance.')
    if args.row_refresh:
        html=html.replace('No-bulk primal PCG: controlled reproduction','Contact row refresh: target initialization').replace('Archived trajectory on the left; fresh target and current-position initialization in the middle and right.', 'Fresh retained control on the left; fresh live-row runs in the middle and right. All three use target initialization.').replace('Each arm was run twice.', 'The live-row arm was run twice.').replace('Current-position control is diagnostic only.', 'Row-refresh control is diagnostic only.')
    if args.native_history or args.history_births or args.al_tangent or args.continuous_gap or args.physical_clip or args.minmap or args.fb_normal or args.fb_continuous_gap or args.native_layout or args.finish_buffers or args.fb_internal_normal or args.fb_radial_tangent or args.fb_full_state or args.al_zero_births or args.native_minmap or args.normal_zero or args.normal_stiffness:
        heading='AL tangent comparison' if args.al_tangent else 'Physical history: births vs every outer' if args.history_births else 'Internal multipliers vs physical history'
        if args.continuous_gap:heading='AL conditional vs continuous gap'
        if args.physical_clip:heading='FB physical-force projection'
        if args.minmap:heading='Projected FB vs min-map'
        if args.fb_normal:heading='Native AL: reverse normal-only FB substitution'
        if args.fb_continuous_gap:heading='Native AL with FB normal: gap comparison'
        if args.native_layout:heading='Projected FB: original Vertex BSR-PCG interface'
        if args.finish_buffers:heading='Projected FB: native finish buffer audit'
        if args.fb_internal_normal:heading='Native normal FB: internal-variable carry'
        if args.fb_radial_tangent:heading='Native normal FB fixed: tangential response'
        if args.fb_full_state:heading='Native FB: contact-variable initialization (position stays TARGET)'
        if args.al_zero_births:heading='Original AL: contact-force initialization (position stays TARGET)'
        if args.native_minmap:heading='Native full-state contact: normal FB vs min-map'
        if args.normal_zero:heading='Zero contact-force births: native AL tangent retained'
        if args.normal_stiffness:heading='Normal-force ablation: FB-derived candidate stiffness retained'
        start=html.index('<h1>');end=html.index('<table>',start)
        html=html[:start]+f'<h1>{heading}</h1><video src="comparison.mp4" controls loop muted playsinline></video><p>All three fresh runs use verified TARGET initialization, 10 ms, 5 outer iterations and PCG10. Complete native contact detection and DAT; no bulk solves. Only the indicated intervention differs. No production acceptance.</p>'+html[end:]
        html=html.replace('Initial-position control is diagnostic only.', 'Current-position initialization is excluded.')
        html=html.replace('<title>No-bulk reproduction</title>',f'<title>{heading}</title>')
        html=html.replace('This reproduces the no-bulk experimental branch, not the separate AL/linear-recovery experiment or production integration.', 'These are controlled diagnostic comparisons. Native Vertex AL low-vibration reproduction remains unresolved; no production repair is claimed.')
    (root/'index.html').write_text(html)
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
