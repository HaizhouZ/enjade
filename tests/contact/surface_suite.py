"""Contact surface fixtures; no alternative solver or historical runner."""
import numpy as np

def build_surface(case):
    from scenes import box,contact,rectangular_cloth_mesh,shell_mass
    from vertex_lab.model.scene import Model
    scenario,subdivision=case.rsplit('-',1)
    ground=scenario=='ground';n=21 if scenario=='fine-cloth' else 11
    q,faces=rectangular_cloth_mesh((-.025,-.025,.001 if ground else .0195),n=n)
    E=1e5 if ground else 8e3;h=.001;nu=.25;B=E*h**3/(12*(1-nu*nu))
    settings=contact(.0005,.4 if ground else 1.5);settings.plane_friction=.4
    settings.margin=.001 if ground else .0005
    if ground:settings.margin=.01;settings.stiffness=100
    if scenario=='sliding':settings.friction=.2
    model=Model.mesh(q,faces,mass=shell_mass(q,faces,.16),
        membrane=(E*h/(2*(1+nu)),E*h*nu/(1-nu*nu),0),bending=(B,0),
        planes=[(0,0,1,0)],contact=settings,collision_thickness=h/2,
        name='cloth_ground_box' if ground else 'cloth_sandwich')
    model.plate_bending(B)
    bodies=[] if ground else [box((.035,.035,.005),5,(0,0,.0055))]
    bodies.append(box((.0125,.0125,.0075),.01,(.00125,.00125,.02 if ground else .08)))
    for body in bodies:
        if body.mass==5:
            if scenario=='tilted':body.points[4:8,2]+=.08*body.points[4:8,0]
            elif scenario=='crease':body.points[[5,7],2]+=.003
            elif scenario=='curved':
                n=5;xy=np.array([(x,y) for y in np.linspace(-.035,.035,n) for x in np.linspace(-.035,.035,n)])
                body.points=np.r_[np.c_[xy,.005+.003*(1-(xy[:,0]/.035)**2)],np.c_[xy,np.full(n*n,-.005)]].astype(np.float32)
                triangles=[]
                for y in range(n-1):
                    for x in range(n-1):
                        a=y*n+x;b=a+1;c=a+n;d=c+1
                        triangles.extend([[a,b,d],[a,d,c],[a+n*n,d+n*n,b+n*n],[a+n*n,c+n*n,d+n*n]])
                perimeter=list(range(n))+[y*n+n-1 for y in range(1,n)]+list(range(n*n-2,n*n-n-1,-1))+[y*n for y in range(n-2,0,-1)]
                for a,b in zip(perimeter,perimeter[1:]+perimeter[:1]):triangles.extend([[a,a+n*n,b+n*n],[a,b+n*n,b]])
                body.triangles=np.asarray(triangles,np.int32)
            elif scenario=='edge':
                body.points[:,0]*=.018/.035;half=np.array([.018,.035,.005]);body.inertia=np.diag(body.mass/3*(half@half-half**2)).astype(np.float32)
        elif scenario=='sliding':body.translation[0]=-.02;body.velocity[0]=.15
        elif scenario=='impact':body.velocity[2]=-.5
        if subdivision=='split':
            t=body.triangles.copy();n=len(body.points);body.points=np.r_[body.points,body.points[t].mean(1)]
            body.triangles=np.array([[v[j],v[(j+1)%3],n+i] for i,v in enumerate(t) for j in range(3)],np.int32)
        body.validate()
    return model.with_bodies(bodies),dict(gravity=(0,0,-9.81),surface_case=case)
