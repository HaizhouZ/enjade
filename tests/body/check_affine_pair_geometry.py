"""Independent affine primitive distance and whole-shape motion certificates."""
# ruff: noqa: E402
from pathlib import Path
import sys
import json
import numpy as np
import tilelang.language as T

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tests/body')]
from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.geometry import pair_distance, rigid_support, shape_direction
from vertex_lab.contact.views import ShapeStateData
from vertex_lab.model.primitive import Primitive
from check_primitive_geometry import table, evaluate, shape_state


@jit
def distance_program():
    ns, nv, nt, nq, nb = T.dynamic('ns nv nt nq nb')
    @T.prim_func
    def main(Shapes:T.Tensor((ns,4),'int32'), Data:T.Tensor((ns,15),'float32'),
             Vertices:T.Tensor((nv,3),'float32'), Triangles:T.Tensor((nt,3),'int32'),
             Q:T.Tensor((1,nq,3),'float32'), Pose:T.Tensor((1,nb,12),'float32'),
             Result:T.Tensor((1,1,7),'float32'), Status:T.Tensor((1,1,2),'int32'),
             Normals:T.Tensor((1,1,3),'float32'), right:T.int32, tolerance:T.float32):
        with T.Kernel(1,threads=32):
            if T.get_thread_binding()==0:
                state=shape_state(Shapes,Data,Triangles,Q,Pose)
                pair_distance(state,Result,Status,0,0,0,right,Normals)
    return main


def moving_state(shapes,data,vertices,pose,motion,radii):
    state=ShapeStateData()
    state.shapes=shapes
    state.data=data
    state.vertices=vertices
    state.pose=pose
    state.motion=motion
    state.radii=radii
    return state


@jit
def support_program():
    ns,nv,nb,nw=T.dynamic('ns nv nb nw')
    @T.prim_func
    def main(Shapes:T.Tensor((ns,4),'int32'),Data:T.Tensor((ns,15),'float32'),
             Vertices:T.Tensor((nv,3),'float32'),Pose:T.Tensor((nw,nb,12),'float32'),
             Motion:T.Tensor((nw,nb,12),'float32'),Radii:T.Tensor((ns,),'float32'),
             Directions:T.Tensor((nw,ns,3),'float32'),Result:T.Tensor((nw,ns,4),'float32')):
        with T.Kernel(nw,threads=32) as w:
            if T.get_thread_binding()==0:
                state=moving_state(Shapes,Data,Vertices,Pose,Motion,Radii)
                for shape in T.serial(ns):
                    n=T.alloc_local((3,),'float32')
                    zero=T.alloc_local((3,),'float32')
                    point=T.alloc_local((3,),'float32')
                    value=T.alloc_local((1,),'float32')
                    for k in T.unroll(3):
                        n[k],zero[k]=Directions[w,shape,k],0
                    rigid_support(state,w,shape,n,zero,point)
                    shape_direction(state,w,shape,n,value)
                    for k in T.unroll(3):
                        Result[w,shape,k]=point[k]
                    Result[w,shape,3]=value[0]
    return main


def pose(center, frame):
    return np.r_[center, np.asarray(frame).T.ravel()]


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    kernel=distance_program()
    # Exact axis cases cannot pass if affine matrices are read as quaternions,
    # if the original sphere radius is retained, or if the shape is rigidified.
    rows=[]
    for scale in (1.,1000.):
        for shear in (0.,.25):
            A=np.array([[1.4,shear,0],[0,.7,0],[0,0,1.2]])
            B=np.diag([.8,1.1,.9])
            shapes=[Primitive.sphere(.02*scale),Primitive.sphere(.02*scale)]
            poses=np.array([pose([0,0,0],A),pose([0,0,.05*scale],B)],np.float32)
            result,status,normal=evaluate(kernel,shapes,poses)
            expected=(.05-.02*(1.2+.9))*scale
            assert status[0]==1,(result,status)
            np.testing.assert_allclose(result[0],expected,atol=scale*1e-7,rtol=0)
            np.testing.assert_allclose(normal,[0,0,-1],atol=2e-5)
            rows.append(dict(scale=scale,shear=shear,distance=float(result[0]),expected=expected))
    # Manufacture true closest points with their shared supporting normal.
    # This gives exact FP64 distances without using the GPU iteration as oracle.
    rng=np.random.default_rng(182)
    for case in range(120):
        shapes=[Primitive.sphere(.02) if (case+i)%2 else Primitive.capsule(.015,.03) for i in range(2)]
        shapes=[shape.transformed(np.eye(3),rng.normal(size=3)*.01) for shape in shapes]
        matrices=[np.eye(3)+rng.normal(size=(3,3))*.16 for _ in range(2)]
        n=rng.normal(size=3);n/=np.linalg.norm(n)
        gap=(.0001,.0005,.02)[case%3]
        pa=rng.normal(size=3)*.1
        xa=pa+matrices[0]@shapes[0].support(-matrices[0].T@n)
        pb=xa-gap*n-matrices[1]@shapes[1].support(matrices[1].T@n)
        poses=np.array([pose(pa,matrices[0]),pose(pb,matrices[1])],np.float32)
        result,status,normal=evaluate(kernel,shapes,poses)
        assert status[0]==1,(case,result,status)
        np.testing.assert_allclose(result[0],gap,atol=1.5e-6,rtol=0)
        # Small gap normals amplify witness error; the support gap certificate
        # is the stronger distance check, independently evaluated below.
        lo=normal@(poses[0,:3]+matrices[0]@shapes[0].support(-matrices[0].T@normal)-poses[1,:3]-matrices[1]@shapes[1].support(matrices[1].T@normal))
        assert result[0]-lo<2e-6,(case,result[0],lo)
        rows.append(dict(case=case,distance=float(result[0]),expected=gap,lower=float(lo)))
    for kind in ('point','edge','triangle'):
        for capsule in (False,True):
            for case in range(12):
                shape=Primitive.capsule(.02,.015) if capsule else Primitive.sphere(.02)
                A=np.eye(3)+rng.normal(size=(3,3))*.16
                n=rng.normal(size=3);n/=np.linalg.norm(n)
                pa=np.array([.01,-.02,.04]);gap=.0005
                target=pa+A@shape.support(-A.T@n)-gap*n
                e=np.cross(n,[1,0,0] if abs(n[0])<.8 else [0,1,0]);e/=np.linalg.norm(e)
                f=np.cross(n,e)
                if kind=='point':q=np.array([target,target,target]);right=-2
                elif kind=='edge':q=np.array([target,target+.03*e,target+.02*e-.02*n]);right=-1
                else:q=np.array([target+.03*e,target-.02*e+.03*f,target-.02*e-.03*f]);right=-1
                result,status,normal=evaluate(kernel,[shape],[pose(pa,A)],right=right,q=q)
                assert status[0]==1,(kind,case,result,status)
                np.testing.assert_allclose(result[0],gap,atol=1.5e-6,rtol=0)
                rows.append(dict(mesh=kind,capsule=capsule,distance=float(result[0]),expected=gap))
    # A capsule parallel to a triangulated face must not pick only one end.
    # The two triangles have different maximizing segments, including ties.
    from check_rigid import box
    shape=Primitive.capsule(.02,.015,rotation=[[0,0,1],[0,1,0],[-1,0,0]])
    body=box('static',center=(0,0,-.02));points=body.points+np.array([0,0,-.02])
    for face,triangle in enumerate(body.triangles):
        result,status,normal=evaluate(kernel,[shape],[pose([0,0,.0201],np.eye(3))],right=-1,q=points[triangle])
        assert status[0]==1,(face,result,status)
        if face>=10:np.testing.assert_allclose(result[0],.0001,atol=2e-7,rtol=0)
        rows.append(dict(box_face=face,distance=float(result[0])))
    # Regression: tilted capsule crossing the diagonal between two triangles.
    A=np.array([[1.,0.,-.000956],[0.,1.,0.],[.000956,0.,1.]])
    center=np.array([-.000019,0.,.020065])
    for face in (10,11):
        triangle=points[body.triangles[face]]
        result,status,normal=evaluate(kernel,[shape],[pose(center,A)],right=-1,q=triangle)
        assert status[0]==1,(face,result,status)
        lower=normal@(center+A@shape.support(-A.T@normal))-max(triangle@normal)
        assert -3e-8<=result[0]-lower<1e-6,(result[0],lower)
        np.testing.assert_allclose(np.linalg.norm(result[1:4]-result[4:7]),result[0],atol=1e-8)
        local=np.linalg.solve(A,result[1:4]-center)
        local=shape.rotation.T@(local-shape.translation)
        core=np.array([0,0,np.clip(local[2],-.015,.015)])
        assert np.linalg.norm(local-core)<=.0200001
        rows.append(dict(tilted_box_face=face,distance=float(result[0]),lower=float(lower)))
    # Entire affine motion, including shear and shape-local offsets; two worlds.
    shapes=[Primitive.sphere(.02).transformed(np.eye(3),[.03,0,0]),Primitive.capsule(.02,.03)]
    integers,data,vertices=table(shapes)
    poses=np.array([[pose(rng.normal(size=3),np.eye(3)+rng.normal(size=(3,3))*.2) for _ in shapes] for _ in range(2)],np.float32)
    motions=np.array([[pose(rng.normal(size=3)*.01,rng.normal(size=(3,3))*.1) for _ in shapes] for _ in range(2)],np.float32)
    directions=rng.normal(size=(2,2,3)).astype(np.float32)
    radii=np.array([shape.radius_from_body_origin() for shape in shapes],np.float32)
    output=gpu.empty((2,2,4))
    support_program()(*[gpu.tensor(x) for x in (integers,data,vertices,poses,motions,radii,directions)],output)
    actual=output.numpy()
    for w in range(2):
        for b,shape in enumerate(shapes):
            A=poses[w,b,3:].reshape(3,3).T.astype(float);dA=motions[w,b,3:].reshape(3,3).T.astype(float);n=directions[w,b].astype(float)
            expected=poses[w,b,:3]+A@shape.support(A.T@n)
            np.testing.assert_allclose(actual[w,b,:3],expected,atol=3e-7,rtol=1e-6)
            minimum=n@(motions[w,b,:3]+dA@shape.support(-dA.T@n))
            assert actual[w,b,3]<=minimum+1e-8,(actual[w,b,3],minimum)
            assert abs(actual[w,b,3]-minimum)<2e-6
    # Coincident shapes retain the existing zero-distance status.
    result,status,normal=evaluate(kernel,[Primitive.sphere(.02)]*2,[pose([0,0,0],np.eye(3))]*2)
    assert status[0]==2 and result[0]==0 and np.all(normal==0)
    (out/'geometry.json').write_text(json.dumps(dict(cases=rows,motion_worlds=2,overlap=True),indent=2))
    print('PASS affine distances',len(rows),'and two-world support/motion certificates',flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
