"""Replay an archived pad-press LP through the same GPU mesh solver and an independent full LP."""
from fractions import Fraction
import json

import numpy as np
from scipy.sparse import csr_matrix

from mesh_lp_reference import highs_reference
from shared_scenes import DeviceSimplex, gpu
from velocity_mesh import VelocityInput


def replay(directory, library):
    with np.load(directory/'failed-step.npz') as z, np.load(directory/'rejected.npz') as rejected:
        with np.load(directory/'model.npz') as model:
            gamma = json.loads(str(model['metadata']))['contact']['dat_gamma']
        ns, n = int(z['ns']), len(z['raw_caps'])
        np.testing.assert_array_equal(z['pairs'], rejected['pairs'])
        np.testing.assert_array_equal(z['normal'], rejected['geometry'][:,:3])
        packed = np.r_[z['raw_caps'],np.zeros(9),z['cost']].astype('f')
        arrays = [z['gpu_val'],z['gpu_bound'],packed,rejected['coeff'],z['gpu_ids'],z['pairs'],z['selected'],
                  np.array([len(z['gpu_ids'])],'i'),np.array([len(z['selected'])],'i'),
                  rejected['geometry'],z['soft_delta'].astype('f'),z['gpu_modes'],z['owner']]
        buffers = [gpu.tensor(np.ascontiguousarray(a)) for a in arrays]
        ptr = [v.data_ptr() for v in buffers]
        unit = gpu.empty((n,))
        q = VelocityInput(0,*ptr[:7],7,n,*ptr[7:9],0,0,gamma,*ptr[9:],ns,arrays[9].shape[1],unit.data_ptr())
        alpha = gpu.zeros((n,))
        dummy = gpu.zeros((9,))
        status = gpu.zeros((3,),dtype='int32')
        lp = DeviceSimplex(library,q,len(z['gpu_ids'])+4*len(z['selected']),dummy,alpha,status,8e-7)
        lp.solve()
        code = int(status.numpy()[2])
        stats = lp.stats.numpy()
        np.testing.assert_array_equal(unit.numpy(),z['unit'])
        result = dict(input=str(directory),status=code,internal_code=int(stats[0]),columns=int(stats[1]),pivots=int(stats[2]))
        if code:
            return result
        A = csr_matrix((z['data'],z['indices'],z['indptr']),shape=z['shape'])
        ref, upper, kept, columns = highs_reference(A,z['rhs'],z['caps'],z['cost'])
        x = alpha.numpy().astype(float)
        result.update(row_count=A.shape[0],variable_count=n,
                      max_row_excess_m=float(max(0,np.max(A@x-z['rhs']))),
                      max_bound_excess=float(max(0,np.max(x-z['caps']),-x.min())),
                      highs_objective=float(z['cost']@ref),gpu_objective=float(z['cost']@x),
                      objective_difference=float(abs(z['cost']@(x-ref))),
                      max_component_difference=float(abs(x-ref).max()))
        exact_objective=sum(Fraction(w)*Fraction(v) for w,v in zip(z['cost'],x))
        certificate_gap=float(upper-exact_objective)
        result.update(highs_rows=kept,highs_columns=columns,certified_objective_gap=certificate_gap)
        if (result['max_row_excess_m']>2e-9 or result['max_bound_excess']>1e-9
                or result['objective_difference']>1e-7 or abs(certificate_gap)>1e-7):
            raise AssertionError(result)
        return result
