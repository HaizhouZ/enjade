"""Readback outside timing: unpack canonical BSR and compare actual operator/RHS."""
w=worlds[0];checks={}
restore(1);w.call('burst');torch.cuda.synchronize()
oldval=w.tensor(assembly_ns['inputs'][2]).cpu().numpy().copy()
oldinv=w.tensor(assembly_ns['inputs'][4]).cpu().numpy().copy()
oldrhs=w.tensor(assembly_ns['inputs'][7]).cpu().numpy().copy()
oldx=w.burst_out.cpu().numpy().copy();oldh=w.burst_history.cpu().numpy().copy()
restore(1);w.call('burst_sym');torch.cuda.synchronize()
val=w.tensor(assembly_ns['sym_inputs'][2]).cpu().numpy()
inv=w.tensor(assembly_ns['inputs'][4]).cpu().numpy();brp=assembly_ns['sym_inputs'][0].cpu().numpy();refs=assembly_ns['sym_inputs'][4].cpu().numpy()
unpacked=np.empty_like(oldval)
for r in range(assembly_ns['n']):
 for at in range(int(rp[r]),int(rp[r+1])):
  off=at-int(rp[r]);ref=int(refs[brp[r//3]+off//3]);i,j=r%3,off%3
  unpacked[at]=val[(ref>>1)*9+(j*3+i if ref&1 else i*3+j)]
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
# Native fixed-body rows are zero while their columns retain joint terms.
# Symmetric storage represents the free-DOF operator; fixed corrections must be zero.
active=np.any(oldinv[:,:3]!=0,axis=1)
active[assembly_ns['soft']*3:]=np.any(oldinv[assembly_ns['soft']*3:]!=0,axis=1)
scalar_rows=np.repeat(np.arange(assembly_ns['n']),np.diff(rp));free_entries=active[scalar_rows]&active[columns]
assert np.all(oldx[~active]==0) and np.all(oldh[~active]==0)
assert np.all(w.burst_out.cpu().numpy()[~active]==0)
checks=dict(matrix_relative_csr=rel(unpacked[free_entries],oldval[free_entries]),inverse_relative_csr=rel(inv,oldinv),rhs_relative_csr=rel(w.tensor(assembly_ns['inputs'][7]).cpu().numpy(),oldrhs),displacement_relative_csr=rel(w.burst_out.cpu().numpy(),oldx),history_relative_csr=rel(w.burst_history.cpu().numpy(),oldh),fixed_dof_count=int((~active).sum()),operator_scope='free-DOF operator; fixed corrections/history verified zero',max_coefficient_difference=float(np.max(np.abs(unpacked[free_entries]-oldval[free_entries]))))
assert checks['matrix_relative_csr']<2e-6 and checks['rhs_relative_csr']<2e-6,checks
assert checks['displacement_relative_csr']<2e-3 and checks['history_relative_csr']<2e-3,checks
refout=w.burst_out.clone();refhist=w.burst_history.clone()
restore(1);w.call('burst_sym');torch.cuda.synchronize()
assert torch.equal(refout,w.burst_out) and torch.equal(refhist,w.burst_history)
checks['deterministic_replay']=True
(assembly_ns['sym_root']/'checkpoint.json').write_text(json.dumps(checks,indent=2))
print('BSR checkpoint verified',checks,flush=True)
