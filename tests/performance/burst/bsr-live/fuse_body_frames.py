"""Replace only adjacent same-stream body state + point calls; retain soft state."""
import tvm_ffi
body_metadata=json.loads((assembly_ns['sym_root']/'body-manifest.json').read_text())
body_fused={mode:NativeKernel(tvm_ffi.load_module(assembly_ns['sym_root']/entry['file']),entry) for mode,entry in body_metadata.items()}
body_choices={entry['input_sha256']:entry['choices'] for entry in manifest_entries.values()}
body_mode_map={'trial':'trial_step','motion':'anchor_bind','anchor':'anchor_accept'}
for w in worlds:
 w.frame_fused=[];last_soft=None;i=0;fusions=0
 while i<len(w.frame):
  event=w.frame[i]
  if event[0]=='kernel' and operation(event[1])=='tile_dual_local_pcg.dual_state_program':last_soft=event[2]
  if event[0]=='kernel' and operation(event[1])=='tile_body_state.body_state_program':
   mode=body_choices[event[1].source_hash][0]
   if mode in body_mode_map and i+1<len(w.frame):
    follow=w.frame[i+1]
    if follow[0]=='kernel' and operation(follow[1])=='tile_body_state.body_points_program' and follow[3]==event[3]:
     wanted='curve' if mode=='motion' else 'publish'
     assert body_choices[follow[1].source_hash][0]==wanted
     assert last_soft is not None
     ba=event[2];pa=follow[2]
     args=(*last_soft[:-1],*ba[1:-3],pa[3],pa[5],w.tensor(native_base.values['BodyRanges']),last_soft[-1])
     w.frame_fused.append(('kernel',body_fused[body_mode_map[mode]],args,event[3]));fusions+=1;i+=2;continue
  w.frame_fused.append(event);i+=1
 assert fusions==62,('expected twenty trial and twenty-one motion/anchor pairs',fusions)
print('Fused body state/point pairs per frame',fusions,flush=True)
