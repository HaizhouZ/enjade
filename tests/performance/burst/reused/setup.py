import sys,ctypes,pickle,json
from pathlib import Path
import numpy as np
import torch
sys.path[:0]=['src','tests/performance']
from vertex_lab.fields import Field
from bsr_runtime import element_records
from scipy.sparse import csr_matrix
root=Path(__file__).resolve().parent
z=np.load(root.parent/'frozen.npz');state=torch.load(root.parent/'extension/state.pt',weights_only=False,map_location='cpu')
with (root.parent/'extension/plan.pkl').open('rb') as f:plan=pickle.load(f)
soft=int(z['soft_n']);n=len(z['rhs']);I=state['AllI'].numpy().ravel();F=state['AllF'].numpy().ravel()
records=element_records(plan,soft)
dtype=np.dtype([('v',np.int32,4),('kind',np.int32),('prior',np.int32),('flags',np.int32),('rest',np.float32,4),('c',np.float32,5),('measure',np.float32)])
elems=np.zeros(sum(len(r) for r in records),dtype=dtype);adj=[[] for _ in range(soft)];neighbors=[set() for _ in range(n)]
GS=state['GeometryScale'].numpy();MS=state['MaterialScale'].numpy();off=0
for kind,rs in enumerate(records):
 if len(rs)==0:continue
 assert kind<2
 for rec in rs:
  e,g,m,*vs=map(int,rec);x=elems[off];x['v']=vs;x['kind']=kind;x['prior']=e;x['measure']=1
  if kind==0:
   x['rest']=state['Geo0'][g,0].numpy()*GS[0];x['c'][:4]=state['Mat0'][m,0].numpy()*MS[0,:4];x['c'][4]=1+float(state['Mat0Tail'][m,0,0])*MS[0,4]
   x['flags']=int(state['Mat0Tail'][m,0,1].numpy().view(np.uint32));x['measure']=float(state['Geo0Tail'][g,0])*GS[1]
  else:
   x['rest'][:2]=state['Geo1'][g,0].numpy()*GS[2:4];x['c'][:2]=state['Mat1'][m,0].numpy()*MS[1,:2];x['flags']=int(state['Mat1Tail'][m,0,0].numpy().view(np.uint32))
  verts=vs[:3 if kind==0 else 4]
  for c,v in enumerate(verts):
   adj[v].append(off*4+c)
   for a in range(3):neighbors[v*3+a].update(j*3+b for j in verts for b in range(3))
  off+=1
# Retain body CSR from the complete native operator; no new body assembly claim.
# Soft rows include all structural contact columns, including currently zero entries.
coff=I[I[Field.contact_offsets]:I[Field.contact_offsets]+len(state['Q32'])+1]
cinc=I[I[Field.contact_inc]:I[Field.contact_inc]+int(coff[-1])]
ids=state['SlotIds'][0].numpy();owners=I[I[Field.vertex_body]:I[Field.vertex_body]+len(state['Q32'])]
for v in range(soft):
 cols=set(range(v*3,v*3+3))
 for code in cinc[coff[v]:coff[v+1]]:
  for j in ids[:,code//4]:
   if j<0:continue
   b=owners[j];cols.update(range(j*3,j*3+3) if b<0 else range(soft*3+b*6,soft*3+b*6+6))
 for a in range(3):neighbors[v*3+a].update(cols)
for vertex,extra in globals().get('symbolic_neighbors',{}).items():
 for axis in range(3):neighbors[vertex*3+axis].update(extra)
# Symbolic support comes from topology and contact IDs, never the oracle matrix.
for row in range(soft*3):
 for col in neighbors[row]:
  if col>=soft*3:neighbors[col].add(row)
for body in range((n-soft*3)//6):
 for a in range(6):neighbors[soft*3+body*6+a].update(range(soft*3,n))
rp=np.r_[0,np.cumsum([len(x) for x in neighbors])].astype(np.int32);columns=np.array([c for row in neighbors for c in sorted(row)],np.uint16)
H=csr_matrix((z['val'],z['col'].astype(np.int32),z['rowptr']),shape=(n,n));bodyvals=np.zeros(len(columns),np.float32)
for r in range(soft*3,n):bodyvals[rp[r]:rp[r+1]]=0 # populated on device by body_rows, never from oracle
un=soft+(n-soft*3)//6;ubs=np.linspace(0,un,25,dtype=np.int32);bounds=np.where(ubs<=soft,ubs*3,soft*3+(ubs-soft)*6).astype(np.int32)
shared=int(max(6*int(rp[b]-rp[a])+3+4*(b-a+1)+320*4+50*4 for a,b in zip(bounds[:-1],bounds[1:])))
shared+=192*(32+12)*4+16
print('structural CSR',len(columns),'shared',shared,flush=True)
mi=np.zeros((n,6),np.float32);us=np.empty(n,np.int32);sz=np.empty(n,np.int32)
for v in range(soft):
 for a in range(3):us[v*3+a]=v*3;sz[v*3+a]=3
for b in range((n-soft*3)//6):
 a=soft*3+b*6;mi[a:a+6]=z['body_inverse'][b];us[a:a+6]=a;sz[a:a+6]=6
cuda=lambda a:torch.from_numpy(np.ascontiguousarray(a)).cuda()
ptrs=['elements','offsets','inc','dest','q','prior0','prior1','F','I','coff','cinc','ids','weights','response','data','pose','plane_state','plane_active','plane_depth','plane_table','body_mass','body_mode','body_plane','joint_ids','joint_jac','joint_weight','body_inverse','coefficient_offsets','coefficient_sources','force_offsets','force_sources','element_blocks','element_forces','entry_rows','body_ranges','joint_offsets','joint_entries','body_partial','joint_partial','block_targets','block_bounds','block_offsets','block_sources','native_args','resident_offsets','resident_elements','resident_inc']
ints=['membrane_elements','native_nf','native_ni','element_block_count','joints','soft','cap','body_offset','mass_offset','inertia_offset','old_offset','area_offset','planes','geometry_n']
class Assembly(ctypes.Structure):_fields_=[(x,ctypes.c_void_p) for x in ptrs]+[(x,ctypes.c_int) for x in ints]+[('dt',ctypes.c_float),('length_scale',ctypes.c_float)]
arrays=[cuda(elems.view(np.uint8)),cuda(np.r_[0,np.cumsum([len(x) for x in adj])].astype(np.int32)),cuda(np.array([c for row in adj for c in row],np.int32))]
dest=np.zeros((sum(map(len,adj)),4),np.int32);idx=0
for v,entries in enumerate(adj):
 cols=columns[rp[v*3]:rp[v*3+1]].astype(np.int32)
 for ax in (1,2):np.testing.assert_array_equal(cols,columns[rp[v*3+ax]:rp[v*3+ax+1]])
 for code in entries:
  e=elems[code//4]
  for b in range(3 if e['kind']==0 else 4):
   at=np.searchsorted(cols,int(e['v'][b])*3);assert np.array_equal(cols[at:at+3],np.arange(int(e['v'][b])*3,int(e['v'][b])*3+3));dest[idx,b]=at
  idx+=1
arrays += [cuda(dest)]
arrays += [state[k].contiguous().cuda() for k in ['AllQ','Prior0','Prior1','AllF','AllI']]
arrays += [cuda(coff),cuda(cinc)]
arrays += [state[k].contiguous().cuda() for k in ['SlotIds','SlotWeights','ContactResponse','ContactData','BodyPose','PlaneState','PlaneActive','PlaneDepth','PlaneTable','BodyMassMatrix','BodyMode','BodyPlaneTangent','JointIds','JointJacobian','JointWeight','BodyInverse']]
# Material state and force are produced exclusively in shared memory.
# Reserved ABI pointers from the rejected global-staging prototype are empty.
from vertex_lab.aot.dispatch import runtime_library
runtime_library()
recs=[cuda(x) for x in records];nt=sum(len(x) for x in records);nb=0
prod_values={k:v.cuda() for k,v in state.items()}
unused=torch.empty(1,device='cuda')
arrays += [unused]*6
arrays += [cuda(np.repeat(np.arange(n,dtype=np.int32),np.diff(rp)))] + [state[k].contiguous().cuda() for k in ['BodyRanges','JointOffsets','JointEntries','BodyPartial','JointPartial']]
arrays += [unused]*4
native_names=['Q32','GeometryScale','MaterialScale',None,'Geo0','Geo0Tail','Mat0','Mat0Tail','Prior0',None,'Geo1','Mat1','Mat1Tail','Prior1']
native_ptrs=[(recs[0] if i==3 else recs[1] if i==9 else prod_values[name]).data_ptr() for i,name in enumerate(native_names)]
native_args=cuda(np.array(native_ptrs,np.uint64))
ro=[0];re=[];ri=np.empty(sum(map(len,adj)),np.int32)
off=arrays[1].cpu().numpy()
for lo,hi in zip(bounds[:-1],bounds[1:]):
 first,last=min(lo//3,soft),min(hi//3,soft)
 ids=sorted({code//4 for v in range(first,last) for code in adj[v]});where={e:i for i,e in enumerate(ids)}
 for v in range(first,last):
  for j,code in enumerate(adj[v]):ri[off[v]+j]=where[code//4]*4+code%4
 re.extend(ids);ro.append(len(re))
arrays += [native_args,cuda(np.array(ro,np.int32)),cuda(np.array(re,np.int32)),cuda(ri)]
from bsr_runtime import topology
bp=topology(plan,soft);desc=bp['full'];br=desc['rows'];ntarget=[];src=[];bof=[0]
owner_block=np.zeros(soft,np.int32)
for b,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):owner_block[min(lo//3,soft):min(hi//3,soft)]=b
maps=[{e:i for i,e in enumerate(re[ro[b]:ro[b+1]])} for b in range(24)]
for vertex in range(soft):
 for at in range(br[vertex],br[vertex+1]):
  col=int(desc['columns'][at])*3
  ntarget.append([int(rp[vertex*3+a])+int(np.searchsorted(columns[rp[vertex*3+a]:rp[vertex*3+a+1]],col)) for a in range(3)])
  for code in desc['contributors'][desc['offsets'][at]:desc['offsets'][at+1]]:
   block,flip=int(code)//2,int(code)%2
   kind=0 if block<bp['kind_offsets'][1] else 1
   arity=3 if kind==0 else 4;count=len(records[kind]);rel=block-bp['kind_offsets'][kind];pair,elem=divmod(rel,count)
   a,b=[(a,b) for a in range(arity) for b in range(a,arity)][pair]
   if flip:a,b=b,a
   original=elem+(len(records[0]) if kind else 0)
   src.append(maps[owner_block[vertex]][original]*16+a*4+b)
  bof.append(len(src))
# Chunk-local destination lists: only real contributions, no repeated full scans.
chunk_tasks=[];chunk_offsets=[0];chunk_src=[];chunk_source_offsets=[0]
block_vertices=np.repeat(np.arange(soft),np.diff(br))
block_lookup={(int(block_vertices[at]),int(desc["columns"][at])):at for at in range(len(ntarget))}
for block in range(24):
 for start in range(0,ro[block+1]-ro[block],192):
  for at in range(int(br[min(bounds[block]//3,soft)]),int(br[min(bounds[block+1]//3,soft)])):
   vertex=int(block_vertices[at]);peer=int(desc["columns"][at]);same=owner_block[vertex]==owner_block[peer]
   if same and peer<vertex:continue
   codes=[code for code in src[bof[at]:bof[at+1]] if start<=code//16<start+192]
   if codes:
    chunk_tasks.append(ntarget[at]+(ntarget[block_lookup[peer,vertex]] if same and peer!=vertex else [-1,-1,-1]));chunk_src.extend(codes);chunk_source_offsets.append(len(chunk_src))
  chunk_offsets.append(len(chunk_tasks))
arrays[39:43]=[cuda(np.array(chunk_tasks,np.int32)),cuda(np.array(chunk_offsets,np.int32)),cuda(np.array(chunk_source_offsets,np.int32)),cuda(np.array(chunk_src,np.int32))]
# Prefix chunk counts indexed by CTA; static material-only planning.
arrays[27]=cuda(np.r_[0,np.cumsum([(ro[b+1]-ro[b]+191)//192 for b in range(24)])].astype(np.int32))
print('resident element executions',len(re),'unique',nt,'shared',shared,flush=True)
spec=Assembly(*[x.data_ptr() for x in arrays],len(recs[0]),len(F),len(I),nb,len(state['JointIds']),soft,state['SlotIds'].shape[2],int(I[Field.vertex_body]),int(I[Field.particle_mass]),int(I[Field.inertia]),int(I[Field.old_q]),int(I[Field.contact_area]) if I[Field.contact_area_enabled] else 0,state['PlaneState'].shape[0],len(state['Q32']),float(F[I[Field.dt]]),float(F[I[Field.length_scale]]))
specdev=cuda(np.frombuffer(bytes(spec),np.uint8).copy())
inputs=[cuda(rp),cuda(columns),cuda(bodyvals),cuda(bounds),cuda(mi),cuda(us),cuda(sz),cuda(z['rhs']),cuda(z['history'])]
outputs=[torch.zeros(n,device='cuda'),torch.zeros(24*5,device='cuda'),torch.zeros(5,device='cuda'),torch.zeros(n,device='cuda'),torch.zeros(n,device='cuda'),torch.zeros(n,device='cuda')]
validation=torch.empty(len(columns)+n+n*6+96,device='cuda')
lib=ctypes.CDLL(str(root/'burst.so'));lib.launch.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_int,ctypes.c_int,ctypes.c_void_p];lib.resources.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
res=(ctypes.c_int*4)();assert lib.resources(shared,res)==0;print('resources',list(res),flush=True);assert res[3]>=1
args=[ctypes.c_void_p(x.data_ptr()) for x in inputs+outputs]+[ctypes.c_int(n),ctypes.c_int(4),spec,ctypes.c_void_p(validation.data_ptr()),ctypes.c_int(0)]
argv=(ctypes.c_void_p*len(args))(*[ctypes.addressof(x) for x in args])
lib.prepare_body.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
def prepare_body():assert lib.prepare_body(inputs[0].data_ptr(),inputs[1].data_ptr(),inputs[2].data_ptr(),ctypes.addressof(spec),n,(n-soft*3)//6,torch.cuda.current_stream().cuda_stream)==0
prepare_body()
def assembled(debug=False):
 args[-1].value=int(debug);assert lib.launch(argv,24,shared,torch.cuda.current_stream().cuda_stream)==0
