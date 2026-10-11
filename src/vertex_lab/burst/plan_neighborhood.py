"""Static BSR-owner neighborhoods. Numeric state never participates in planning."""
import numpy as np

def plan_neighborhood(offsets,sources,capacity=192,max_tasks=128,membrane_count=None):
    members=[set(map(int,sources[offsets[k]:offsets[k+1]]//16)) for k in range(len(offsets)-1)]
    element_tasks={}
    for k,es in enumerate(members):
        for e in es:element_tasks.setdefault(e,[]).append(k)
    empty=[k for k,es in enumerate(members) if not es]
    remaining={k for k,es in enumerate(members) if es};patches=[]
    while remaining:
        seed=min(remaining);tasks=[];elements=set();frontier={seed}
        while frontier and len(tasks)<max_tasks:
            feasible=[k for k in frontier if len(elements|members[k])<=capacity and (membrane_count is None or sum(41 if e<membrane_count else 25 for e in elements|members[k])<=4096)]
            if not feasible:break
            k=min(feasible,key=lambda k:(len(members[k]-elements)/max(1,len(members[k])),len(members[k]-elements),k))
            tasks.append(k);remaining.remove(k);frontier.remove(k)
            for e in members[k]-elements:frontier.update(t for t in element_tasks[e] if t in remaining)
            elements.update(members[k])
        assert tasks,'element capacity too small for one owner'
        patches.append((tasks,sorted(elements)))
    for tasks,elements in patches:
        take=min(max_tasks-len(tasks),len(empty))
        tasks.extend(empty[:take]);del empty[:take]
    for begin in range(0,len(empty),max_tasks):patches.append((empty[begin:begin+max_tasks],[]))
    return patches
if __name__=='__main__':
    from pathlib import Path
    z=np.load(Path(__file__).with_name('layout-topology.npz'));o=z['offsets'];s=z['sources'];nt=int(z['nt'])
    for cap in (128,192,256):
        ps=plan_neighborhood(o,s,cap,128)
        print(cap,len(ps),sum(len(es) for _,es in ps)/nt,max(map(lambda p:len(p[1]),ps)),flush=True)
