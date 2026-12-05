"""Import the reference membrane and hinge elastic coefficients into native uipc."""
import numpy as np
from uipc import view
from uipc.constitution import NeoHookeanShell, ElasticModuli2D, DiscreteShellBending


def apply_reference_cloth(cloth, model, density):
    faces = np.asarray(model['tri_indices'], dtype=int)
    points = np.asarray(model['rest'][:int(faces.max())+1], dtype=float)
    radii = np.asarray(model['collision_thickness'][:len(points)], dtype=float)
    if not np.all(radii == radii[0]) or radii[0] <= 0:
        raise ValueError('Reference import requires uniform positive material half-thickness')
    radius = float(radii[0])
    thickness = 2*radius
    membrane = np.asarray(model['tri_materials'], dtype=float)
    NeoHookeanShell().apply_to(cloth, moduli=ElasticModuli2D.youngs_poisson(1e6,.25),
                              mass_density=density, thickness=radius)
    view(cloth.triangles().find('mu'))[:] = membrane[:,0]/thickness
    view(cloth.triangles().find('lambda'))[:] = membrane[:,1]/thickness
    # Native hinge energy = kappa * 3 L^2 / (A1+A2) * delta_theta^2.
    # Reference hinge energy = 0.5 * edge_stiffness * rest_length * delta_theta^2.
    DiscreteShellBending().apply_to(cloth, bending_stiffness=0.)
    area_by_edge = {}
    for tri in faces:
        a,b,c = points[tri]
        area = .5*np.linalg.norm(np.cross(b-a,c-a))
        for i in range(3):
            key = tuple(sorted((int(tri[i]),int(tri[(i+1)%3]))))
            area_by_edge.setdefault(key,[]).append(area)
    source = {}
    for ids, prop, length in zip(model['edge_indices'],model['edge_bending_properties'],model['edge_rest_length']):
        if ids[0]>=0 and ids[1]>=0:
            source[tuple(sorted(map(int,ids[2:4])))]=.5*float(prop[0])*float(length)
    stiffness = view(cloth.edges().find('bending_stiffness')).reshape(-1)
    matched = []
    for i,ids in enumerate(cloth.edges().topo().view().reshape(-1,2)):
        key = tuple(sorted(map(int,ids)))
        areas = area_by_edge[key]
        if len(areas)!=2:
            continue
        coefficient = source[key]
        length2 = np.sum((points[ids[1]]-points[ids[0]])**2)
        metric = 3*length2/sum(areas)
        stiffness[i] = coefficient/metric
        matched.append(abs(stiffness[i]*metric-coefficient))
    np.testing.assert_allclose(cloth.triangles().find('mu').view().reshape(-1)*thickness,membrane[:,0],rtol=1e-13)
    np.testing.assert_allclose(cloth.triangles().find('lambda').view().reshape(-1)*thickness,membrane[:,1],rtol=1e-13)
    return {'constitution':'NeoHookeanShell', 'full_thickness':thickness,
            'surface_mu_range':[float(membrane[:,0].min()),float(membrane[:,0].max())],
            'surface_lambda_range':[float(membrane[:,1].min()),float(membrane[:,1].max())],
            'interior_hinges':len(matched),'max_hinge_energy_coefficient_error':max(matched,default=0.),
            'source_membrane_damping_range':[float(membrane[:,2].min()),float(membrane[:,2].max())],
            'damping_equivalence':False}
