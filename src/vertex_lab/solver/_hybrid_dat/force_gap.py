from inspect import getclosurevars
from cutlass.cute.runtime import load_module
from vertex_lab.common import runtime as gpu


def physical_gap(s, plane_library):
    complete = s.complete
    plane = s.plane.data.table
    assert plane.shape[1]==1 and s.outer_finish_call is None
    radius_plane = plane[0,0,3:4]
    geometric_plane = plane[0,0,7:8]
    def use_surface():
        radius_plane.copy_(geometric_plane)
    for name in ('prediction','prediction_continue'):
        build, predict = getattr(complete,name)
        setattr(complete,name,(build,use_surface,predict))
    module = load_module(str(plane_library))
    for attr,key in [('prediction_complete','prediction'),('prediction_complete_continue','continued'),('anchor_complete','outer')]:
        old = getattr(complete,attr)
        new = gpu.BoundLaunch(module[key],*old._arguments)
        setattr(complete,attr,new)
        if key=='outer':
            assert old in s.dual_calls
            s.dual_calls = tuple(new if x is old else x for x in s.dual_calls)
    # Only the two geometry publication stages consume the replacement settings.
    # Admission, candidate search and DAT retain the original settings tensor.
    settings = s.integration.settings
    assert abs(settings[0,0].item()-.0005)<1.e-10
    force = settings.clone()
    force[0,0:1].zero_()
    old_arg, new_arg = settings.as_cute(1),force.as_cute(1)
    calls = []
    for schedule in s.refresh_calls:
        stages=list(schedule)
        for i in (3,5):
            bound=getclosurevars(stages[i]).nonlocals['bound']
            args=list(bound._arguments)
            args[args.index(old_arg)] = new_arg
            stages[i]=gpu.BoundLaunch(bound._function,*args)
        calls.append(tuple(stages))
    s.refresh_calls=tuple(calls)
    return module,force


def cloth_fb_gap(s, directory):
    module, settings = physical_gap(s, directory / "any.so")
    for name in ("prediction", "prediction_continue"):
        build, reset, predict = getattr(s.complete, name)
        setattr(s.complete, name, (build, reset, gpu.BoundLaunch(module["predict_planes"], *predict._arguments)))
    schedules = []
    for schedule in s.refresh_calls:
        stages = list(schedule)
        for i, key in ((3, "response_publish_fused"), (5, "response_birth")):
            stages[i] = gpu.BoundLaunch(module[key], *stages[i]._arguments)
        schedules.append(tuple(stages))
    s.refresh_calls = tuple(schedules)

    plane_radius = s.plane.data.table[0, 0, 3:4]
    def cloth_plane(call):
        def assemble(*args):
            plane_radius.fill_(0.0005)
            call(*args)
            plane_radius.fill_(0.0)
        return assemble
    for name in ("call_material", "call_contact"):
        if hasattr(s.assembly, name):
            setattr(s.assembly, name, cloth_plane(getattr(s.assembly, name)))

    recovery = load_module(str(directory / "recovery.so"))
    calls = list(s.contact_recovery.calls)
    bound = getclosurevars(calls[-1]).nonlocals["bound"]
    calls[-1] = gpu.BoundLaunch(recovery["planes"], *bound._arguments)
    s.contact_recovery.calls = tuple(calls)
    return module, settings, recovery
