"""Native rigid/cloth clamp fixture and visualization."""
import numpy as np
from controlled_clamp import DT, FRAMES

def build_specimen(kind,mu):
    from controlled_clamp import build
    from vertex_lab.model.scene import Model
    from vertex_lab.model.body_model import BodyModel
    from vertex_lab.common import runtime as gpu
    original,mass=build(mu)
    if kind=='cloth':return original,mass,np.arange(len(mass))
    assert kind=='rigid'
    q=original.rest.numpy()[:len(mass)].astype(float)
    centroid=np.einsum('v,vi->i',mass,q)/mass.sum()
    points=q-centroid
    inertia=np.eye(3)*np.einsum('v,vi,vi->',mass,points,points)-np.einsum('v,vi,vj->ij',mass,points,points)
    inertia=(inertia+inertia.T)/2
    inertia[0,0]+=float(mass.sum())*.001**2/12
    inertia[1,1]+=float(mass.sum())*.001**2/12
    plate=BodyModel(points,original.data.tri_indices.numpy(),float(mass.sum()),inertia,
                    translation=centroid,name='free_rigid_sheet')
    model=Model.mesh([],bodies=[*original.bodies,plate],planes=[],contact=original.contact,
                     name='controlled_rigid_clamp').with_joints(original.joints)
    ids=np.flatnonzero(model.data.vertex_body.numpy()==2)
    thickness=np.zeros(len(model.rest),np.float32);thickness[ids]=.0005
    model.data.collision_thickness=gpu.tensor(thickness)
    assert np.allclose(plate.world_points(),q,rtol=0,atol=1e-9)
    assert np.array_equal(plate.triangles,original.data.tri_indices.numpy())
    assert len(ids)==len(mass) and np.isclose(plate.mass,float(mass.sum()),rtol=0,atol=1e-15)
    model.validate()
    return model,mass,ids


def video(out,traces,level,names=None,filename=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    if names is None:names=[f'{kind}-{law}-load{level}' for kind in ('rigid','cloth') for law in ('fb','minmap')]
    columns=(len(names)+1)//2
    fig,axes=plt.subplots(2,columns,figsize=(5*columns,6),squeeze=False);artists={}
    for ax,name in zip(axes.flat,names):
        ax.set(xlim=(-28,33),ylim=(-2,4),title=name,xlabel='X [mm]',ylabel='Z [mm]')
        plate,=ax.plot([],[],'gray',lw=.7);sheet,=ax.plot([],[],color='tab:blue',lw=.7);point,=ax.plot([],[],'ro',ms=4)
        ax.axvline(0,color='k',ls='--',lw=.7)
        m=np.load(out/name/'model.npz');tri=m['surface_tri_indices'];ids=traces[name]['ids'];mask=np.isin(tri,ids).all(axis=1)
        artists[name]=(plate,sheet,point,tri[~mask],tri[mask])
    title=fig.suptitle('');fig.tight_layout();writer=FFMpegWriter(fps=30,codec='libx264',extra_args=['-pix_fmt','yuv420p'])
    with writer.saving(fig,str(out/(filename or f'load{level}.mp4')),110):
        for frame in range(0,FRAMES+1,4):
            for name in names:
                v=traces[name];plate,sheet,point,tp,ts=artists[name]
                for line,tri in ((plate,tp),(sheet,ts)):
                    coords=v['q'][frame,tri[:,[0,1,2,0]]][:,:,[0,2]]*1000
                    coords=np.concatenate([coords,np.full((len(coords),1,2),np.nan)],axis=1).reshape(-1,2);line.set_data(coords[:,0],coords[:,1])
                p=v['q'][frame,v['ids'][len(v['ids'])//2]]*1000;point.set_data([p[0]],[p[2]])
            title.set_text(f't={frame*DT:.3f}s | same center marker / actual motion, no displacement amplification')
            writer.grab_frame()
    plt.close(fig)

