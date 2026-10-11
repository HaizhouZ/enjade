"""Setup-only contributor ordering and immutable native-index expansion."""
import numpy as np


def reorder_owners(plan, destinations, topology_order):
    offsets, ids0, ids1, sources, membrane = plan
    rank = {int(k): i for i,k in enumerate(topology_order)}
    # Keep every full warp's lane composition intact. Only move whole warps;
    # there is no CTA barrier requiring four warps to share a loop length.
    full=(len(ids0)//32)*32
    def position(lo):
        centers=sorted(min(rank[k] for k in (ids0[i],ids1[i]) if k>=0)
                       for i in range(lo,lo+32))
        return centers[16]
    starts=sorted(range(0,full,32),key=lambda lo:(position(lo),lo))
    order=[i for lo in starts for i in range(lo,lo+32)]+list(range(full,len(ids0)))
    new = [[0], [], [], [], []]
    for i in order:
        new[1].append(ids0[i]); new[2].append(ids1[i])
        new[3].extend(sources[offsets[i]:offsets[i+1]])
        new[0].append(len(new[3])); new[4].append(membrane[i])
    assert sorted(zip(new[1],new[2]))==sorted(zip(ids0,ids1))
    return new


def expand_indices(plan, native_records, nmem):
    offsets, ids0, ids1, sources, membrane = plan
    assert len(native_records[0])==nmem
    records=[np.asarray(r,dtype=np.int32).reshape(-1,7) for r in native_records]
    warp_offsets=[]; blocks=[]; lengths=[]; cursor=0
    for i in range(len(ids0)):
        lengths.extend((membrane[i],offsets[i+1]-offsets[i]-membrane[i]))
    for lo in range(0,len(ids0),32):
        hi=min(lo+32,len(ids0))
        for kind in (0,1):
            warp_offsets.append(cursor)
            nslots=max(lengths[2*i+kind] for i in range(lo,hi))
            block=np.zeros((nslots,8,32),dtype=np.int32)
            for i in range(lo,hi):
                begin=offsets[i]+(membrane[i] if kind else 0)
                for slot in range(lengths[2*i+kind]):
                    code=int(sources[begin+slot]);e=code>>8
                    assert (e>=nmem)==bool(kind)
                    row=records[kind][e-(nmem if kind else 0)]
                    block[slot,0,i-lo]=code&255
                    block[slot,1:,i-lo]=row
                    assert np.array_equal(block[slot,1:,i-lo],row)
            blocks.append(block.ravel());cursor+=block.size
            assert cursor<2**31
    packed=np.concatenate(blocks) if blocks else np.empty(0,np.int32)
    assert packed.size==cursor
    expanded=[np.asarray(warp_offsets,np.int32),np.asarray(ids0,np.int32),
              np.asarray(ids1,np.int32),packed,np.asarray(lengths,np.int32)]
    # Decode through the exact consumer address formula, including incomplete warps.
    for i in range(len(ids0)):
        for kind in (0,1):
            begin=offsets[i]+(membrane[i] if kind else 0)
            for slot in range(lengths[2*i+kind]):
                at=warp_offsets[2*(i//32)+kind]+slot*256+i%32
                code=int(sources[begin+slot]);e=code>>8
                assert packed[at]==code&255
                assert np.array_equal(packed[at+32:at+256:32],records[kind][e-(nmem if kind else 0)])
    return expanded


def footprint(plan, elements, nmem):
    offsets,ids0,ids1,sources,mem=plan
    # A request-sector model, not a prediction of cache misses or L2 throughput.
    q_sectors=0;issued_slots=0;contributions=len(sources);cta_vertices=[]
    for lo in range(0,len(ids0),128):
        vertices=set()
        for i in range(lo,min(lo+128,len(ids0))):
            for code in sources[offsets[i]:offsets[i+1]]:
                e=int(code)>>8;vertices.update(map(int,elements[e]['v'][:3 if e<nmem else 4]))
        cta_vertices.append(len(vertices))
    for lo in range(0,len(ids0),32):
        hi=min(lo+32,len(ids0))
        for kind in (0,1):
            sizes=[mem[i] if kind==0 else offsets[i+1]-offsets[i]-mem[i] for i in range(lo,hi)]
            max_count=max(sizes);issued_slots+=32*max_count
            for slot in range(max_count):
                # Each corner Q float4 is a separate vector load across the warp.
                for corner in range(3 if kind==0 else 4):
                    sectors=set()
                    for i,count in zip(range(lo,hi),sizes):
                        if slot<count:
                            code=int(sources[offsets[i]+(mem[i] if kind else 0)+slot]);e=code>>8
                            sectors.add(int(elements[e]['v'][corner])//2)
                    q_sectors+=len(sectors)
    return dict(q_request_sectors=q_sectors,contributor_lane_utilization=contributions/issued_slots,
                mean_cta_vertices=float(np.mean(cta_vertices)),max_cta_vertices=max(cta_vertices),
                evaluations=contributions)
