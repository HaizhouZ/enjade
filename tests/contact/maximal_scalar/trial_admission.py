"""W1 mesh experiment that evaluates the unchanged FB law over the detection band."""

from pathlib import Path
import cutlass
from cutlass import cute
from cutlass.cute.runtime import load_module
from vertex_lab.contact import contact_area as area


@cute.jit
def stage_band(
    pair,
    key,
    distance,
    w,
    first: cutlass.Int32,
    known_slot=None,
    support_given=None,
    *,
    arg_history_data: cute.Tensor,
    arg_history_keys: cute.Tensor,
    arg_history_response_geometry: cute.Tensor,
    arg_history_response_heads: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
):
    area._stage_active_response(
        pair,
        key,
        distance,
        w,
        known_slot,
        support_given,
        arg_history_data=arg_history_data,
        arg_history_keys=arg_history_keys,
        arg_history_response_geometry=arg_history_response_geometry,
        arg_history_response_heads=arg_history_response_heads,
        arg_integration_integers=arg_integration_integers,
        arg_integration_status=arg_integration_status,
    )


def export_cross(directory):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "trial_contact_area", directory / "trial_contact_area.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for factory in (module.persistent_geometry, module.response_geometry):
        args = module.aot_arguments(factory, (False,))
        cute.compile(
            factory, *args, options="--gpu-arch sm_89 --opt-level 2"
        ).export_to_c(str(directory), factory.__name__ + "_cross")


def export(directory):
    area._stage_response = stage_band
    for factory in (area.persistent_geometry, area.response_geometry):
        args = area.aot_arguments(factory, (False,))
        cute.compile(
            factory, *args, options="--gpu-arch sm_89 --opt-level 2"
        ).export_to_c(str(directory), factory.__name__)


def install(s, directory, *, crossing=False):
    from inspect import getclosurevars
    from shared_scenes import gpu

    lib = load_module(
        str(directory / ("trial_crossing.so" if crossing else "trial_admission.so"))
    )
    schedule = []
    for stages, original in zip(s.refresh_calls, s.contact.refresh_calls):
        assert all(a is b for a, b in zip(stages, original))
        stages = list(stages)
        for i, name in [(1, "persistent_geometry"), (2, "response_geometry")]:
            arguments = getclosurevars(original[i]).nonlocals["arguments"]
            if crossing:
                args = list(arguments())
                # The extra read-only trial view precedes integration.settings in both signatures.
                settings = s.integration.settings.as_cute(1)
                index = args.index(settings)
                args.insert(index, s.integration.trial.as_cute(2))
                stages[i] = gpu.BoundLaunch(lib[name + "_cross"], *args)
            else:
                stages[i] = gpu.BoundLaunch.from_arguments(lib[name], arguments)
        schedule.append(tuple(stages))
    s.refresh_calls = tuple(schedule)
    return lib


if __name__ == "__main__":
    import sys

    (export_cross if len(sys.argv) > 2 else export)(Path(sys.argv[1]))
