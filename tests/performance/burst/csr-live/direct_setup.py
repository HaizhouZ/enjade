"""Preplan scalar CSR destinations and native element incidence, no numeric oracle."""
from collections import defaultdict
contrib=defaultdict(list)
for e,el in enumerate(a['elems']):
 arity=3 if el['kind']==0 else 4
 vs=el['v'][:arity]
 for i in range(arity):
  for j in range(i,arity):
   v,u=int(vs[i]),int(vs[j]);ii,jj=(i,j) if v<=u else (j,i)
   contrib[min(v,u),max(v,u)].append(e*16+ii*4+jj)
rows_cpu=rp;cols_cpu=columns;destinations=[];offsets=[0];sources=[]
def at(v,u):
 out=[]
 for j in range(3):
  row=v*3+j;start=int(rows_cpu[row]);end=int(rows_cpu[row+1]);idx=start+int(np.searchsorted(cols_cpu[start:end],u*3))
  assert idx+3<=end and int(cols_cpu[idx])==u*3
  out.append(idx)
 return out
for v in range(soft):
 peers=set(int(c)//3 for c in cols_cpu[rows_cpu[v*3]:rows_cpu[v*3+1]])|{v}
 for u in sorted(peers):
  if u<v:continue
  if u==v:dst=[-(v*3+j)-1 for j in range(3)]+[-1]*3
  else:dst=at(v,u)+(at(u,v) if u<soft else [-1]*3)
  destinations.append(dst);sources.extend(contrib.get((v,u),()));offsets.append(len(sources))
a['direct_tasks']=len(destinations);a['direct_nt']=len(a['elems'])
a['direct_dst']=cuda(np.array(destinations,np.int32));a['direct_offsets']=cuda(np.array(offsets,np.int32));a['direct_sources']=cuda(np.array(sources,np.int32))
a['direct_rows']=cuda(np.repeat(np.arange(n,dtype=np.int32),np.diff(rp)))
factor_extent=((a['direct_nt']+3)//4)*4 if os.environ.get('BURST_LAYOUT_AB')=='1' else a['direct_nt']
a['direct_factors']=torch.empty((32,factor_extent),device='cuda');a['direct_forces']=torch.empty((12,a['direct_nt']),device='cuda')
for name in ('dst','offsets','sources','rows','factors','forces'):a['arrays'].append(a['direct_'+name])
a['direct_lib']=ctypes.CDLL(str(live_root/os.environ.get('BURST_DIRECT_LIB','direct_register.so')))
a['direct_lib'].direct=getattr(a['direct_lib'],'direct_soft') if os.environ.get('BURST_OVERLAP')=='1' else a['direct_lib'].direct
a['direct_lib'].direct.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*8+[ctypes.c_int]+[ctypes.c_void_p]*4
print('Direct scalar CSR',a['direct_tasks'],'owners',len(sources),'contributions',a['direct_nt'],'element evaluations',flush=True)

if os.environ.get("BURST_DIRECT_LIB", "").startswith("direct_contact_rows"):
 assert 3*(int(np.diff(rp)[:soft*3].max())+3)<=256, "contact row workspace capacity exceeded"

a["direct_active"]=torch.empty(soft+1,device="cuda",dtype=torch.int32)
a["arrays"].append(a["direct_active"])

if os.environ.get("BURST_DIRECT_LIB", "")=="direct_contact_rows_material.so":
 a["direct_blocks"]=torch.empty(a["direct_nt"]*16*9,device="cuda")
 a["arrays"].append(a["direct_blocks"])

if os.environ.get("BURST_PUBLICATION_AB")=="1":
 a["direct_before_lib"]=ctypes.CDLL(str(live_root/"direct_register.so"))
 a["direct_before_lib"].direct.argtypes=a["direct_lib"].direct.argtypes

if os.environ.get("BURST_OVERLAP")=="1":
 a["direct_lib"].direct_body.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]+[ctypes.c_void_p]*3
