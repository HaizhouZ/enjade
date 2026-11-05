"""Independent offline quadrature for the FP32 split-contact-work implementation."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from contact_work import contact_work


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(17);count=64
    f=lambda x:np.asarray(x,np.float32)
    n=np.zeros((count,3),np.float32);n[:,2]=1
    prior=np.zeros((count,8),np.float32);prior[:,:3]=f(rng.normal(0,.1,(count,3)));prior[:,2]=abs(prior[:,2]);prior[:,4:7]=n;prior[:,7]=f(rng.uniform(.1,1,count))
    param=np.zeros((count,16),np.float32);param[:,12]=f(rng.uniform(0,2,count));param[:,14]=f(rng.uniform(0,.001,count))
    state=dict(prior=prior,parameters=param,kn=f(10**rng.uniform(2,5,count)),kt=f(10**rng.uniform(2,5,count)),slip=f(rng.normal(0,.001,(count,3))),depth=f(rng.normal(0,.001,count)))
    step=f(rng.normal(0,.002,(count,3)));amounts=f([1/(1<<j) for j in range(9)])
    # Include exact no-motion and frictionless rows, activation and offset crossings.
    step[0]=0;param[1,12]=0;state['kt'][2]=0
    actual=contact_work(state,step,amounts)
    errors=[]
    for i in range(count):
        dn=float(step[i,2]);depth=float(state['depth'][i]);offset=float(param[i,14]);kn=float(state['kn'][i]);kt=float(state['kt'][i]);mu=float(param[i,12]);old=prior[i,:3].astype(float)
        a=old[:2]-kt*state['slip'][i,:2].astype(float);b=-kt*step[i,:2].astype(float)
        points=[0.,1.]
        if dn!=0:points.append(depth/dn)
        for off in (0.,offset):
            origin=old[2]+kn*(depth-off);slope=-kn*dn
            if slope!=0:points.append(-origin/slope)
            roots=np.roots([b@b-mu*mu*slope*slope,2*(a@b-mu*mu*origin*slope),a@a-mu*mu*origin*origin])
            points.extend(float(r.real) for r in roots if abs(r.imag)<1e-12)
        def integrand(t):
            dep=depth-dn*t;fn=max(0,old[2]+kn*(dep-(offset if dep>=0 else 0)))
            tangent=a+b*t;length=np.linalg.norm(tangent)
            if length>mu*fn and length>0:tangent=tangent*(mu*fn/length)
            return -float(prior[i,7])*(fn*dn+tangent@step[i,:2].astype(float))
        for j,alpha in enumerate(amounts):
            bounds=sorted(set([0,float(alpha)]+[x for x in points if 0<x<alpha]))
            expected=sum(quad(integrand,lo,hi,epsabs=1e-12,epsrel=1e-10)[0] for lo,hi in zip(bounds[:-1],bounds[1:]))
            error=abs(float(actual[i,j])-expected)
            errors.append(dict(row=i,choice=j,actual_J=float(actual[i,j]),expected_J=expected,error_J=error))
            assert error<=2e-8+2e-4*abs(expected),errors[-1]
    (args.output/'integral.json').write_text(json.dumps(dict(checks=len(errors),max_error_J=max(x['error_J'] for x in errors),rows=errors),indent=2))
    print('PASS',len(errors),max(x['error_J'] for x in errors))


if __name__=='__main__':main()
