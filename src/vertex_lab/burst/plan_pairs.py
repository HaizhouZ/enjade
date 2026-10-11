"""Static ownership plan: two outputs, one private ordered union of elements."""
from collections import defaultdict

def plan_pairs(offsets, sources, destinations, elements, nmem, order):
    assert len(offsets)==len(destinations)+1 and offsets[0]==0 and offsets[-1]==len(sources)
    assert all(int(a)<=int(b) for a,b in zip(offsets[:-1],offsets[1:]))
    assert sorted(order)==list(range(len(destinations)))
    assert 0<=nmem<=len(elements)
    assert all(0<=int(c)//16<len(elements) for c in sources)
    streams = [list(map(int, sources[a:b])) for a,b in zip(offsets[:-1], offsets[1:])]
    groups = defaultdict(list)
    for k, stream in enumerate(streams):
        rows = {int(elements[c//16]['v'][(c//4)%4]) for c in stream}
        assert len(rows) <= 1
        groups[next(iter(rows)) if rows else -k-1].append(k)
        assert len({c//16 for c in stream}) == len(stream)
    rank={k:i for i,k in enumerate(order)}
    pairs=[]
    for tasks in groups.values():
        pending=set(tasks)
        while pending:
            k=min(pending,key=lambda t:(destinations[t,0]>=0,-len(streams[t]),t));pending.remove(k)
            eset={c//16 for c in streams[k]}
            other=max(pending,key=lambda t:(len(eset & {c//16 for c in streams[t]}),-abs(rank[t]-rank[k]),-t)) if pending else -1
            if other>=0:pending.remove(other)
            pairs.append((k,other))
    def schedule_key(pair):
        k,j=pair
        union={c//16 for c in streams[k]} | ({c//16 for c in streams[j]} if j>=0 else set())
        m=sum(e<nmem for e in union)
        return destinations[k,0]>=0,m,len(union)-m,min(rank[t] for t in pair if t>=0)
    pairs.sort(key=schedule_key)
    ids0=[];ids1=[];ofs=[0];src=[];mem=[]
    for k,j in pairs:
        assert j<0 or destinations[j,0]>=0
        ids0.append(k);ids1.append(j)
        left={c//16:c%16 for c in streams[k]};right={c//16:c%16 for c in streams[j]} if j>=0 else {}
        union=sorted(left.keys()|right.keys());mem.append(sum(e<nmem for e in union))
        recovered=[[],[]]
        for e in union:
            assert e<(1<<23), "packed element index exceeds signed int32"
            mask=int(e in left)+2*int(e in right)
            a=(left[e] if e in left else right[e])//4
            if mask==3:assert left[e]//4==right[e]//4
            b0=left[e]%4 if e in left else a;b1=right[e]%4 if e in right else a
            src.append((e<<8)|(a<<6)|(b0<<4)|(b1<<2)|mask)
            if mask&1:recovered[0].append(e*16+a*4+b0)
            if mask&2:recovered[1].append(e*16+a*4+b1)
        assert recovered[0]==streams[k] and recovered[1]==(streams[j] if j>=0 else [])
        ofs.append(len(src))
    assert sorted(k for pair in pairs for k in pair if k>=0)==list(range(len(streams)))
    return [ofs,ids0,ids1,src,mem]
