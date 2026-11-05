"""FP32 contact work for distinct normal/tangent stiffness, diagnostic only.

Same projected AL law and nine trial lengths as native line search. Piecewise
analytic integration splits at depth/activation/Coulomb boundaries. Bulk, ABD and
joint contributions and the original step-selection kernel remain native.
"""
import numpy as np


def contact_work(state, step, amounts):
    n=state['prior'][:,4:7];history=state['prior'][:,:3]
    kn,kt=state['kn'],state['kt'];mu=state['parameters'][:,12]
    depth=state['depth'];offset=state['parameters'][:,14]
    dn=np.sum(n*step,axis=1);oldn=np.sum(n*history,axis=1)
    slip=state['slip'];sn=np.sum(n*slip,axis=1)
    a=history-n*oldn[:,None]-kt[:,None]*(slip-n*sn[:,None])
    b=-kt[:,None]*(step-n*dn[:,None])
    aa=np.sum(a*a,axis=1);ab=np.sum(a*b,axis=1);bb=np.sum(b*b,axis=1)
    ad=np.sum(a*step,axis=1);bd=np.sum(b*step,axis=1)
    slope=-kn*dn
    roots=[np.zeros_like(depth),np.ones_like(depth)]
    def ratio(x,y):
        return np.divide(x,y,out=np.ones_like(x),where=y!=0)
    roots.append(ratio(depth,dn))
    for branch in (0,1):
        origin=oldn+kn*(depth-np.float32(branch)*offset)
        roots.append(ratio(-origin,slope))
        qa=bb-mu*mu*slope*slope
        qb=2*(ab-mu*mu*origin*slope)
        qc=aa-mu*mu*origin*origin
        disc=qb*qb-4*qa*qc
        root=-np.float32(.5)*(qb+np.where(qb>=0,np.float32(1),np.float32(-1))*np.sqrt(np.maximum(disc,0)))
        roots.append(np.where((qa!=0)&(disc>=0),ratio(root,qa),np.where((qa==0)&(qb!=0),ratio(-qc,qb),np.float32(1))))
        roots.append(np.where((qa!=0)&(disc>=0)&(root!=0),ratio(qc,root),np.float32(1)))
    bounds=np.sort(np.clip(np.stack(roots,axis=1),0,1),axis=1)
    result=[]
    tiny=np.float32(1e-30)
    for amount in amounts:
        total=np.zeros_like(depth)
        for j in range(bounds.shape[1]-1):
            lo=np.minimum(bounds[:,j],amount);hi=np.minimum(bounds[:,j+1],amount)
            width=hi-lo;mid=(hi+lo)*np.float32(.5)
            dep=depth-dn*mid
            fn=np.maximum(0,oldn+kn*(dep-np.where(dep>=0,offset,np.float32(0))))
            norm2=np.maximum(0,aa+mid*(2*ab+mid*bb))
            sliding=(norm2>mu*mu*fn*fn)&(fn>0)&(mu>0)&(width>0)
            work=-fn*dn*width
            sticking=(fn>0)&(mu>0)&~sliding
            work-=np.where(sticking,(ad+bd*mid)*width,np.float32(0))
            # Sliding: integral -mu*fn*tangent.dot(step)/|tangent|.
            # Since b=-kt*step_t, integration by parts gives mu/kt *
            # ([fn*r] - fn' integral(r)). Evaluate the norm difference stably.
            r0=np.sqrt(np.maximum(0,aa+lo*(2*ab+lo*bb)))
            r1=np.sqrt(np.maximum(0,aa+hi*(2*ab+hi*bb)))
            speed=np.sqrt(bb);safe=np.maximum(speed,tiny)
            u0=(ab+bb*lo)/safe;u1=(ab+bb*hi)/safe
            perp=np.maximum(0,aa-ab*ab/np.maximum(bb,tiny))
            same=u0*u1>=0
            sign=np.where(u0+u1>=0,np.float32(1),np.float32(-1))
            logratio=np.where(same,sign*np.log(np.maximum((np.abs(u1)+r1)/np.maximum(np.abs(u0)+r0,tiny),tiny)),
                              np.log(np.maximum((np.abs(u0)+r0)*(np.abs(u1)+r1)/np.maximum(perp,tiny),tiny)))
            integral=((u1*r1-u0*r0)+perp*logratio)/(2*safe)
            diff=width*(2*ab+bb*(lo+hi))/np.maximum(r0+r1,tiny)
            slide=mu/np.maximum(kt,tiny)*(fn*diff+slope*(width*(r0+r1)*np.float32(.5)-integral))
            constant=-mu*fn*(ad+bd*mid)/np.maximum(np.sqrt(norm2),tiny)*width
            work+=np.where(sliding,np.where((bb>0)&(kt>0),slide,constant),np.float32(0))
            total+=work
        result.append(total*state['prior'][:,7])
    return np.stack(result,axis=1)


class ContactWork:
    def __init__(self,adapter):
        self.adapter=adapter
        self.search=adapter.solver.linesearch
        self.native_terms=self.search.call_terms
        self.search.call_terms=self.terms
        self.checked=0

    def terms(self):
        self.native_terms()
        a=self.adapter;st=a.state
        dx=a.data.displacement.numpy().reshape(-1)
        step=np.asarray(st['J']@dx).reshape(-1,3)
        amounts=np.asarray([1/(1<<i) for i in range(9)],np.float32)
        physical=contact_work(st,step,amounts)
        linear=np.sum(st['f']*step,axis=1)
        quadratic=np.einsum('mi,mij,mj->m',step,st['h'],step)
        correction=physical+linear[:,None]*amounts-quadratic[:,None]*(np.float32(.5)*amounts*amounts)
        work=self.search.work.numpy()
        nodes=a.data.displacement.numel()//3
        tasks=max(nodes,a.data.bodies+len(a.model.joints)) if a.data.body_dofs==12 else nodes
        start=(tasks+127)//128
        if self.checked<10 or a.outer in (751,901,1051,1201,1501,1651,4001,4201,4351,4501,4651,4801):
            # Independent native-formula check before replacing contact work.
            native=dict(st,prior=st['native_prior'],kn=st['native_prior'][:,3],kt=st['native_prior'][:,3])
            native_physical=contact_work(native,step,amounts)
            lf=np.sum(st['native_force']*step,axis=1)
            qf=np.einsum('mi,mij,mj->m',step,st['native_H'],step)
            expected=(native_physical+lf[:,None]*amounts-qf[:,None]*(np.float32(.5)*amounts*amounts)).sum(axis=0,dtype=np.float32)
            actual=work[start:,:9].sum(axis=0,dtype=np.float32)
            error=float(abs(actual-expected).max(initial=0))
            a.pending['native_contact_work_error_J']=error
            assert error<=2e-6+2e-4*float(abs(expected).max(initial=0)), ('Native contact work',error,expected,actual)
            self.checked+=1
        work[start:]=0
        work[start,:9]=correction.sum(axis=0,dtype=np.float32)
        assert np.isfinite(work).all() and physical.dtype==np.float32
        self.search.work.copy_(work)
