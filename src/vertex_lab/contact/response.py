"""Shared projected contact response and physical-force history transport."""

import tilelang.language.common as T

from vertex_lab.common.math import dot


@T.macro
def normal_complementarity(gap, multiplier, compliance, fb, result):
    """Physical-force increment: result=(F,K,phi,w,c,d), before projection."""
    a = T.alloc_var("float32", init=0.0)
    b = T.alloc_var("float32", init=compliance)
    phi = T.alloc_var("float32", init=0.0)
    scaled = T.alloc_var("float32", init=compliance * multiplier)
    if fb:
        magnitude = T.alloc_var("float32", init=T.max(T.abs(gap), scaled))
        if magnitude > 0:
            x = T.alloc_var("float32", init=gap / magnitude)
            y = T.alloc_var("float32", init=scaled / magnitude)
            radius = T.alloc_var("float32", init=T.sqrt(x * x + y * y))
            a = 1.0 - x / radius
            if x > 0:
                a = (y / radius) * (y / (radius + x))
            b = compliance * (x / radius) * (x / (radius + y))
            phi = gap * (x / (radius + y) - 1.0)
            if x > 0:
                phi = -2.0 * scaled * (x / (radius + x + y))
    else:
        phi = -T.min(gap, scaled)
        if gap <= scaled:
            a = 1.0
            b = 0.0
    d = T.alloc_var("float32", init=1.01 * b + 0.01 * a * a * compliance)
    result[0] = multiplier + phi / d
    result[1] = a / d
    result[2] = phi
    result[3] = a
    result[4] = b
    result[5] = d


@T.macro
def contact_frame(normal, basis):
    axis = T.alloc_var("int32", init=0)
    if T.abs(normal[1]) < T.abs(normal[axis]):
        axis = 1
    if T.abs(normal[2]) < T.abs(normal[axis]):
        axis = 2
    vector = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        vector[k] = T.float32(k == axis)
        basis[0, k] = normal[k]
    for k in T.unroll(3):
        basis[1, k] = normal[(k+1)%3]*vector[(k+2)%3]-normal[(k+2)%3]*vector[(k+1)%3]
    length = T.sqrt(basis[1,0]*basis[1,0]+basis[1,1]*basis[1,1]+basis[1,2]*basis[1,2])
    for k in T.unroll(3):
        basis[1,k] /= length
    for k in T.unroll(3):
        basis[2,k] = normal[(k+1)%3]*basis[1,(k+2)%3]-normal[(k+2)%3]*basis[1,(k+1)%3]


@T.macro
def fb_tangent_response(normal, slip, history, compliance, friction, force, curvature, normal_force):
    """Frozen radial FB in physical force coordinates; no internal multiplier."""
    basis = T.alloc_local((3,3), "float32")
    contact_frame(normal, basis)
    ft = T.alloc_local((2,), "float32")
    gt = T.alloc_local((2,), "float32")
    fn = T.max(normal_force, 0.0)
    for j in T.unroll(2):
        ft[j], gt[j] = 0.0, 0.0
        for k in T.unroll(3):
            ft[j] += basis[j+1,k]*history[k]
            gt[j] += basis[j+1,k]*slip[k]
    for k in T.unroll(3):
        force[k] = 0.0
        for l in T.unroll(3):
            curvature[k,l] = 0.0
    if fn > 0 and friction > 0:
        a = T.sqrt(gt[0]*gt[0]+gt[1]*gt[1])
        length = T.alloc_var("float32", init=T.sqrt(ft[0]*ft[0]+ft[1]*ft[1]))
        radius = friction*fn
        if length > radius:
            # The predicted normal force can shrink the disk after history
            # transport. Radial FB needs an admissible evaluation point;
            # project only this local copy, never the stored physical history.
            scale = radius/length
            for j in T.unroll(2):
                ft[j] *= scale
            length = radius
        s = 0.5*(compliance[0]+compliance[1])
        b = s*(radius-length)
        root = T.sqrt(a*a+b*b)
        h = T.alloc_var("float32", init=root-b)
        if b >= 0 and root+b > 0:
            h = a*a/(root+b)
        den = T.alloc_var("float32", init=s*length+a-h)
        if a+b+root > 0:
            # a-h = a+b-root = 2*a*b/(a+b+root). Do not subtract
            # h from a: tiny positive cone radii otherwise round den to zero.
            den = s*length + b*(2.0*a/(a+b+root))
        numerator = s*h
        for j in T.unroll(2):
            f = T.alloc_var("float32", init=0.0)
            kappa = T.alloc_var("float32", init=0.0)
            if den >= 0 and numerator > den:
                # Divide numerator and denominator by e before evaluating F,K.
                # Tiny retained forces can make e overflow although F,K are
                # finite. den=0 uses the same continuous 1/e -> 0 limit.
                inverse_e = den/numerator
                scaled_d = 1.01+0.01*compliance[j]*inverse_e
                kappa = inverse_e/scaled_d
                f = ((0.01+0.01*compliance[j]*inverse_e)/scaled_d)*ft[j]-kappa*gt[j]
            else:
                e = T.alloc_var("float32", init=0.0)
                if den != 0:
                    e = numerator/den
                d = 1.01*e+0.01*compliance[j]
                if d > 0:
                    kappa = 1.0/d
                    f = ft[j]-(gt[j]+e*ft[j])/d
            if kappa >= 0:
                for k in T.unroll(3):
                    force[k] += basis[j+1,k]*f
                    for l in T.unroll(3):
                        curvature[k,l] += basis[j+1,k]*basis[j+1,l]*kappa


@T.macro
def project_recovered_force(normal, friction, force):
    normal_component = dot(normal, force)
    normal_force = T.max(0.0, normal_component)
    tangent = T.alloc_local((3,), "float32")
    for k in T.unroll(3):
        tangent[k] = force[k] - normal_component * normal[k]
    length = T.sqrt(dot(tangent, tangent))
    scale = T.min(1.0, friction * normal_force / T.max(length, 1e-30))
    for k in T.unroll(3):
        force[k] = normal_force * normal[k] + scale * tangent[k]
    return normal_force


@T.macro
def projected_force(
    normal, slip, multiplier, depth, offset, stiffness, friction, force,
    form=0, compliance=0.0, tangent_compliance=None, curvature=None,
):
    effective = T.if_then_else(depth < 0, depth, depth - offset)
    old_normal = dot(multiplier, normal)
    normal_force = T.alloc_var("float32", init=0.0)
    normal_stiffness = T.alloc_var("float32", init=stiffness)
    if form == 0:
        normal_force = T.max(0.0, old_normal + stiffness * effective)
    else:
        normal_stiffness = 0.0
        if compliance > 0:
            row = T.alloc_local((6,), "float32")
            normal_complementarity(
                -effective, T.max(old_normal, 0.0), compliance, form == 2, row
            )
            normal_force = row[0]
            normal_stiffness = row[1]
    normal_slip = dot(normal, slip)
    tangent_stiffness = T.alloc_var("float32", init=0.0)
    if form == 2:
        if tangent_compliance is None:
            raise ValueError("FB requires both directional tangent compliances")
        h = T.alloc_local((3,3), "float32")
        tf = T.alloc_local((3,), "float32")
        fb_tangent_response(normal, slip, multiplier, tangent_compliance, friction, tf, h, normal_force)
        for k in T.unroll(3):
            force[k] = normal[k]*normal_force+tf[k]
            if curvature is not None:
                for j in T.unroll(3):
                    curvature[k,j] = h[k,j]+normal_stiffness*normal[k]*normal[j]
    else:
        tangent = T.alloc_local((3,), "float32")
        for k in T.unroll(3):
            tangent[k] = (
                multiplier[k]
                - normal[k] * old_normal
                - stiffness * (slip[k] - normal[k] * normal_slip)
            )
        length = T.sqrt(dot(tangent, tangent))
        limit = friction * T.max(normal_force, 0.0)
        if length > limit and length > 0:
            for k in T.unroll(3):
                tangent[k] *= limit / length
        for k in T.unroll(3):
            force[k] = normal[k] * normal_force + tangent[k]
        tangent_stiffness = T.if_then_else(
            limit > 0, stiffness * T.min(1.0, limit / T.max(length, 1e-30)), 0.0
        )
        if curvature is not None:
            for k in T.unroll(3):
                for j in T.unroll(3):
                    curvature[k,j] = tangent_stiffness*T.float32(k==j)+(T.if_then_else(form!=0 or normal_force>0,normal_stiffness,0.0)-tangent_stiffness)*normal[k]*normal[j]
    return normal_force, normal_slip, tangent_stiffness, normal_stiffness


@T.macro
def warmstart_force(
    history, previous, normal, live, first, parameters, force,
    preserve_loaded=False,
):
    """Transport physical force; tangent-penalty history is a separate update."""
    friction, alpha, gamma, initial = parameters
    alignment = T.alloc_var("float32", init=0.0)
    ln = T.alloc_var("float32", init=0.0)
    for k in T.unroll(3):
        alignment += previous[k] * normal[k]
        ln += history[k] * previous[k]
    stiff = T.alloc_var("float32", init=initial)
    if live and alignment > 0.5:
        tangent = T.alloc_local((3,), "float32")
        ln = T.max(ln, 0.0)
        for k in T.unroll(3):
            tangent[k] = history[k] - ln * previous[k]
        projection = dot(tangent, normal)
        for k in T.unroll(3):
            tangent[k] -= projection * normal[k]
        scale = T.min(1.0, friction * ln / T.max(T.sqrt(dot(tangent, tangent)), 1e-30))
        decay = T.if_then_else(
            first != 0 and not (preserve_loaded and ln > 0), alpha * gamma, 1.0
        )
        for k in T.unroll(3):
            force[k] = decay * (
                ln * normal[k] + tangent[k] * scale
            )
        stiff = T.max(stiff, history[3] * T.if_then_else(first != 0, gamma, 1.0))
    else:
        for k in T.unroll(3):
            force[k] = 0.0
    return stiff
