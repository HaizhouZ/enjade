"""Upper 3x3 BSR numeric storage; runtime row incidence and transpose flags."""
sym_root=live_root.parent/'bsr-live'
sym_pairs={};sym_refs=[];sym_cols=[];sym_rp=[0]
for v in range(n//3):
 rows=[columns[rp[v*3+j]:rp[v*3+j+1]] for j in range(3)]
 assert all(np.array_equal(rows[0],r) for r in rows[1:]),('nonblock row',v)
 assert len(rows[0])%3==0
 for triple in rows[0].reshape(-1,3):
  u=int(triple[0])//3;assert np.array_equal(triple,np.arange(u*3,u*3+3))
  pair=(min(v,u),max(v,u));ix=sym_pairs.setdefault(pair,len(sym_pairs))
  sym_cols.append(u);sym_refs.append(ix*2+int(v>u))
 sym_rp.append(len(sym_cols))
sbrp=np.array(sym_rp,np.int32);sbcol=np.array(sym_cols,np.uint16);sbref=np.array(sym_refs,np.int32)
symdst=a['direct_dst'].cpu().numpy().copy()
scalar_rows=np.repeat(np.arange(n),np.diff(rp))
def address(at):
 row=int(scalar_rows[at]);off=at-int(rp[row]);ref=int(sbref[sbrp[row//3]+off//3]);aa,bb=row%3,off%3
 return (ref//2)*9+(bb*3+aa if ref&1 else aa*3+bb)
for i in range(len(symdst)):
 for j in range(3):
  if symdst[i,j]>=0:symdst[i,j]=address(int(symdst[i,j]))
 symdst[i,3:]=-1
# The diagonal inverse and RHS arrays remain exactly the existing native format.
def bcost(lo,hi):return ((38*int(sbrp[hi//3]-sbrp[lo//3])+3)&~3)+4*(hi-lo)+4*(5*(threads//32)+5)
def bpartition(limit):
 out=[0];ix=0
 while ix<len(units)-1:
  end=ix
  while end+1<len(units) and units[end+1]-units[ix]<=threads and bcost(int(units[ix]),int(units[end+1]))<=limit:end+=1
  if end==ix:return None
  out.append(int(units[end]));ix=end
 return out
low,high=1,100000
while low<high:
 mid=(low+high)//2;bb=bpartition(mid)
 if bb is not None and len(bb)<=blocks+1:high=mid
 else:low=mid+1
bb=np.array(bpartition(low),np.int32);assert len(bb)==blocks+1
si=[cuda(sbrp),cuda(sbcol),torch.empty(len(sym_pairs)*9,device='cuda'),cuda(bb),cuda(sbref)]+a['inputs'][4:]
a['sym_inputs']=si;a['sym_dst']=cuda(symdst);a['sym_shared']=max(bcost(int(lo),int(hi)) for lo,hi in zip(bb[:-1],bb[1:]))
tile_offsets=[0];tile_ids=[];local_refs=np.empty(len(sbref),np.uint16)
for lo,hi in zip(bb[:-1],bb[1:]):
 begin,end=int(sbrp[lo//3]),int(sbrp[hi//3]);unique={}
 for j in range(begin,end):
  block=int(sbref[j])>>1;local=unique.setdefault(block,len(unique));local_refs[j]=local*2+(int(sbref[j])&1)
 assert len(unique)*2<65536
 tile_ids.extend(unique);tile_offsets.append(len(tile_ids))
a['sym_tiles']=[cuda(np.array(tile_offsets,np.int32)),cuda(np.array(tile_ids,np.int32)),cuda(local_refs)]
a['arrays'].extend(a['sym_tiles'])
a['sym_shared']=max(36*(tile_offsets[k+1]-tile_offsets[k])+4*int(sbrp[hi//3]-sbrp[lo//3])+4*(hi-lo)+4*(5*(threads//32)+5) for k,(lo,hi) in enumerate(zip(bb[:-1],bb[1:])))
solver_inputs=si[:5]+a['sym_tiles']+si[5:]
a['sym_args']=[ctypes.c_void_p(x.data_ptr()) for x in solver_inputs+a['outputs']]+[ctypes.c_int(n),ctypes.c_int(4)]+[ctypes.c_void_p(0)]*4+[ctypes.c_int(soft)]
a['arrays'].extend(si+[a['sym_dst']])
a['sym_lib']=ctypes.CDLL(str(sym_root/'burst.so'));a['sym_lib'].launch.argtypes=a['lib'].launch.argtypes
a['sym_pub']=ctypes.CDLL(str(sym_root/'assemble.so'));a['sym_pub'].direct.argtypes=a['direct_lib'].direct.argtypes
r=np.zeros(4,np.int32);a['sym_lib'].resources.argtypes=[ctypes.c_int,ctypes.c_void_p]
assert a['sym_lib'].resources(a['sym_shared'],r.ctypes.data)==0
assert int(r[3])*24>=blocks,('cooperative occupancy',r)
a['sym_shared']=int(a['sym_shared'])
a['sym_metadata']=dict(unique_blocks=len(sym_pairs),oriented_blocks=len(sbcol),shared=a['sym_shared'],resource=r.tolist(),numeric_bytes=si[2].numel()*4,csr_numeric_bytes=a['inputs'][2].numel()*4)
print('SYMMETRIC BSR',a['sym_metadata'],flush=True)
(sym_root/'layout.json').write_text(json.dumps(a['sym_metadata'],indent=2))

a['sym_root']=sym_root
