"""Independent float64 reference for the current physical-force FB law."""
import numpy as np

def reference(g,s,f,mu,fb=True):
    # Independent force-variable residual and frozen block, using float64.
    fn=max(f[0],0.);r=np.hypot(g[0],s[0]*fn)
    w=1-g[0]/r if r else 0.;c=s[0]*(1-s[0]*fn/r) if r else s[0]
    phi=r-g[0]-s[0]*fn
    if not fb:
        w,c=(1.,0.) if g[0]<=s[0]*fn else (0.,s[0])
        phi=-min(g[0],s[0]*fn)
    d=1.01*c+.01*w*w*s[0]
    F=np.array([fn+phi/d,0.,0.]);K=np.array([w/d,0.,0.])
    residual=np.array([-phi,0.,0.]);D=np.array([d,1.,1.]);W=np.array([w,0.,0.])
    radius_fn=max(F[0],0.)
    if radius_fn>0 and mu>0:
        ft=np.array(f[1:],dtype=float,copy=True);ell=np.linalg.norm(ft);disk=mu*radius_fn
        if ell>disk:ft*=disk/ell;ell=disk
        a=np.linalg.norm(g[1:]);b=np.mean(s[1:])*(disk-ell)
        radius=np.hypot(a,b);h=radius-b
        if b>=0 and radius+b>0:h=a*a/(radius+b)
        denominator=a+np.mean(s[1:])*mu*radius_fn-radius
        if not fb:
            P=min(a,b)
            h=a-P
            denominator=np.mean(s[1:])*ell+P
        e=np.mean(s[1:])*h/denominator if denominator else 0.
        D[1:]=1.01*e+.01*s[1:];W[1:]=1
        residual[1:]=g[1:]+e*ft
        F[1:]=ft-residual[1:]/D[1:];K[1:]=1/D[1:]
    return F,K,residual,D,W
