"""Shared projected contact response and physical-force history transport."""

import cutlass
from cutlass import cute

from vertex_lab.common.fields import Field
from vertex_lab.common.math import dot


@cute.jit
def normal_complementarity(gap, multiplier, compliance, fb, result):
    """Physical-force increment: result=(F,K,phi,w,c,d), before projection."""
    a = cutlass.Float32(0.0)
    b = cutlass.Float32(compliance)
    phi = cutlass.Float32(0.0)
    scaled = cutlass.Float32(compliance * multiplier)
    if fb:
        magnitude = cutlass.Float32(max(abs(gap), scaled))
        if magnitude > 0:
            x = cutlass.Float32(gap / magnitude)
            y = cutlass.Float32(scaled / magnitude)
            radius = cutlass.Float32(cute.math.sqrt(x * x + y * y))
            a = 1.0 - x / radius
            if x > 0:
                a = (y / radius) * (y / (radius + x))
            b = compliance * (x / radius) * (x / (radius + y))
            phi = gap * (x / (radius + y) - 1.0)
            if x > 0:
                phi = -2.0 * scaled * (x / (radius + x + y))
    else:
        phi = -min(gap, scaled)
        if gap <= scaled:
            a = 1.0
            b = 0.0
    d = cutlass.Float32(1.01 * b + 0.01 * a * a * compliance)
    result[0] = multiplier + phi / d
    result[1] = a / d
    result[2] = phi
    result[3] = a
    result[4] = b
    result[5] = d


@cute.jit
def contact_frame(normal, basis):
    axis = cutlass.Int32(0)
    if abs(normal[1]) < abs(normal[axis]):
        axis = 1
    if abs(normal[2]) < abs(normal[axis]):
        axis = 2
    vector = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        vector[k] = cutlass.Float32(k == axis)
        basis[0, k] = normal[k]
    for k in cutlass.range_constexpr(3):
        basis[1, k] = normal[(k+1)%3]*vector[(k+2)%3]-normal[(k+2)%3]*vector[(k+1)%3]
    length = cute.math.sqrt(basis[1,0]*basis[1,0]+basis[1,1]*basis[1,1]+basis[1,2]*basis[1,2])
    for k in cutlass.range_constexpr(3):
        basis[1,k] /= length
    for k in cutlass.range_constexpr(3):
        basis[2,k] = normal[(k+1)%3]*basis[1,(k+2)%3]-normal[(k+2)%3]*basis[1,(k+1)%3]


@cute.jit
def radial_tangent_response(normal, slip, history, compliance, friction, force, curvature, normal_force, fb):
    """Freeze the selected radial complementarity law in physical-force coordinates."""
    basis = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float32)
    contact_frame(normal, basis)
    ft = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    gt = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
    fn = max(normal_force, 0.0)
    for j in cutlass.range_constexpr(2):
        ft[j], gt[j] = 0.0, 0.0
        for k in cutlass.range_constexpr(3):
            ft[j] += basis[j+1,k]*history[k]
            gt[j] += basis[j+1,k]*slip[k]
    for k in cutlass.range_constexpr(3):
        force[k] = 0.0
        for l in cutlass.range_constexpr(3):
            curvature[k,l] = 0.0
    if fn > 0 and friction > 0:
        a = cute.math.sqrt(gt[0]*gt[0]+gt[1]*gt[1])
        length = cutlass.Float32(cute.math.sqrt(ft[0]*ft[0]+ft[1]*ft[1]))
        radius = friction*fn
        if length > radius:
            # The predicted normal force can shrink the disk after history
            # transport. Radial FB needs an admissible evaluation point;
            # project only this local copy, never the stored physical history.
            scale = radius/length
            for j in cutlass.range_constexpr(2):
                ft[j] *= scale
            length = radius
        s = 0.5*(compliance[0]+compliance[1])
        b = s*(radius-length)
        h = max(a-b, cutlass.Float32(0))
        den = s*length + min(a,b)
        if fb:
            root = cute.math.sqrt(a*a+b*b)
            h = cutlass.Float32(root-b)
            if b >= 0 and root+b > 0:
                h = a*a/(root+b)
            den = cutlass.Float32(s*length+a-h)
            if a+b+root > 0:
                den = s*length + b*(2.0*a/(a+b+root))
        numerator = s*h
        for j in cutlass.range_constexpr(2):
            f = cutlass.Float32(0.0)
            kappa = cutlass.Float32(0.0)
            if den >= 0 and numerator > den:
                # Divide numerator and denominator by e before evaluating F,K.
                # Tiny retained forces can make e overflow although F,K are
                # finite. den=0 uses the same continuous 1/e -> 0 limit.
                inverse_e = den/numerator
                scaled_d = 1.01+0.01*compliance[j]*inverse_e
                kappa = inverse_e/scaled_d
                f = ((0.01+0.01*compliance[j]*inverse_e)/scaled_d)*ft[j]-kappa*gt[j]
            else:
                e = cutlass.Float32(0.0)
                if den != 0:
                    e = numerator/den
                d = 1.01*e+0.01*compliance[j]
                if d > 0:
                    kappa = 1.0/d
                    f = ft[j]-(gt[j]+e*ft[j])/d
            if kappa >= 0:
                for k in cutlass.range_constexpr(3):
                    force[k] += basis[j+1,k]*f
                    for l in cutlass.range_constexpr(3):
                        curvature[k,l] += basis[j+1,k]*basis[j+1,l]*kappa


@cute.jit
def project_recovered_force(normal, friction, force):
    normal_component = dot(normal, force)
    normal_force = max(0.0, normal_component)
    tangent = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        tangent[k] = force[k] - normal_component * normal[k]
    length = cute.math.sqrt(dot(tangent, tangent))
    scale = min(1.0, friction * normal_force / max(length, 1e-30))
    for k in cutlass.range_constexpr(3):
        force[k] = normal_force * normal[k] + scale * tangent[k]
    return normal_force


@cute.jit
def mesh_soft_contact_width(integers, world, ids, weights):
    offset = integers[world, Field.body_soft_contact_width]
    width = cutlass.Float32(0)
    if offset != 0:
        deformable = cutlass.Boolean(False)
        for corner in cutlass.range_constexpr(4):
            vertex = ids[corner]
            if vertex >= 0 and weights[corner] != 0:
                owner = integers[world, integers[world, Field.vertex_body] + vertex]
                if owner < 0:
                    deformable = True
                else:
                    width = max(width, integers[world, offset + owner].bitcast(cutlass.Float32))
        if not deformable:
            width = 0.0
    return width


@cute.jit
def projected_force(normal, slip, multiplier, depth, friction, force,
                    form, compliance, tangent_compliance, curvature=None, soft_width=0.0):
    normal_force = cutlass.Float32(0.0)
    normal_stiffness = cutlass.Float32(0.0)
    if compliance > 0:
        row = cute.make_rmem_tensor(cute.make_layout((6,)), cutlass.Float32)
        old = max(dot(multiplier, normal), 0.0)
        rho = cutlass.Float32(0.01) * compliance
        shift = min(soft_width, rho * old)
        normal_complementarity(-depth + shift, old, compliance, form == 2, row)
        normal_force, normal_stiffness = row[0], row[1]
        if soft_width > 0.0:
            limit = soft_width / rho
            residual, a, d = row[2], row[3], row[5]
            remaining = residual - d * (limit - old) - a * (soft_width - shift)
            denominator = d
            if remaining < 0.0:
                denominator += a * rho
                residual += a * (shift - rho * old)
            else:
                residual -= a * (soft_width - shift)
            normal_force = old + residual / denominator
            normal_stiffness = a / denominator
    h = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float32)
    tf = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
    radial_tangent_response(normal, slip, multiplier, tangent_compliance, friction, tf, h, normal_force, form == 2)
    for k in cutlass.range_constexpr(3):
        force[k] = normal[k]*normal_force+tf[k]
        if cutlass.const_expr(curvature is not None):
            assert curvature is not None
            for j in cutlass.range_constexpr(3):
                curvature[k,j] = h[k,j]+normal_stiffness*normal[k]*normal[j]
    return normal_force, dot(normal, slip)


@cute.jit
def warmstart_force(
    history, previous, normal, live, first, parameters, force,
    preserve_loaded=False,
):
    """Transport physical force; tangent-penalty history is a separate update."""
    friction, alpha, gamma, initial = parameters
    alignment = cutlass.Float32(0.0)
    ln = cutlass.Float32(0.0)
    for k in cutlass.range_constexpr(3):
        alignment += previous[k] * normal[k]
        ln += history[k] * previous[k]
    stiff = cutlass.Float32(initial)
    if live and alignment > 0.5:
        tangent = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        ln = max(ln, 0.0)
        for k in cutlass.range_constexpr(3):
            tangent[k] = history[k] - ln * previous[k]
        projection = dot(tangent, normal)
        for k in cutlass.range_constexpr(3):
            tangent[k] -= projection * normal[k]
        scale = min(1.0, friction * ln / max(cute.math.sqrt(dot(tangent, tangent)), 1e-30))
        decay = (alpha * gamma if first != 0 and not (preserve_loaded and ln > 0) else 1.0)
        for k in cutlass.range_constexpr(3):
            force[k] = decay * (
                ln * normal[k] + tangent[k] * scale
            )
        stiff = max(stiff, history[3] * (gamma if first != 0 else 1.0))
    else:
        for k in cutlass.range_constexpr(3):
            force[k] = 0.0
    return stiff
