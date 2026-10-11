import ctypes
native_rf=rf;native_base=base;native_initialize=initialize;native_init_args=args_saved
native_response=base.values['ContactResponse'].clone();nhistory=rf.history.clone()
assembly_ns=dict(globals())
exec(compile((root/'setup.py').read_text(),str(root/'setup.py'),'exec'),assembly_ns)
assembled=assembly_ns['assembled'];outputs=assembly_ns['outputs'];spec=assembly_ns['spec'];specdev=assembly_ns['specdev']
name_map=dict(q='AllQ',prior0='Prior0',prior1='Prior1',F='AllF',I='AllI',ids='SlotIds',weights='SlotWeights',response='ContactResponse',data='ContactData',pose='BodyPose',plane_state='PlaneState',plane_active='PlaneActive',plane_depth='PlaneDepth',plane_table='PlaneTable',body_mass='BodyMassMatrix',body_mode='BodyMode',body_plane='BodyPlaneTangent',joint_ids='JointIds',joint_jac='JointJacobian',joint_weight='JointWeight',body_inverse='BodyInverse',body_ranges='BodyRanges',joint_offsets='JointOffsets',joint_entries='JointEntries',body_partial='BodyPartial',joint_partial='JointPartial')
for key,name in name_map.items():setattr(spec,key,native_base.values[name].data_ptr())
from vertex_lab.fields import Field
layout=native_base.values['AllI'][0].cpu()
spec.coff=native_base.values['AllI'].data_ptr()+int(layout[Field.contact_offsets])*4
spec.cinc=native_base.values['AllI'].data_ptr()+int(layout[Field.contact_inc])*4
specdev.copy_(torch.from_numpy(np.frombuffer(bytes(spec),np.uint8).copy()).cuda())
assembly_ns['prod_values'].update(native_base.values)
pointers=[(assembly_ns['recs'][0] if i==3 else assembly_ns['recs'][1] if i==9 else native_base.values[name]).data_ptr() for i,name in enumerate(assembly_ns['native_names'])]
assembly_ns['native_args'].copy_(torch.tensor(pointers,dtype=torch.uint64,device='cuda'))
assembly_ns['args'][7].value=native_base.residual.data_ptr()
assembly_ns['args'][8].value=native_rf.history.data_ptr()
print('input deviations',float((nhistory.flatten()-assembly_ns['inputs'][8]).norm()/nhistory.norm()),float((native_base.values['AllQ'].cpu()-assembly_ns['state']['AllQ']).norm()),flush=True)
prepared_rhs=native_base.residual.clone()
def reset_all():
 native_base.values['ContactResponse'].copy_(native_response);native_rf.history.copy_(nhistory);native_base.residual.copy_(prepared_rhs)
 torch.cuda.synchronize()
def native_complete():native_initialize(*native_init_args);native_rf.solve()
def contact_prepare():
 native_base.local._run('contact_response',0)
 if hasattr(native_base.local,'contact_area'):native_base.local.contact_area.apply()
def integrated():
 contact_prepare()
 native_base.body_owner.local('init',rf=True)
 assembly_ns['prepare_body']()
 assembled(False)
exec(compile((root.parent/'csr-live/setup.py').read_text(),str(root.parent/'csr-live/setup.py'),'exec'))
exec(compile((root/'multi.py').read_text(),str(root/'multi.py'),'exec'))
