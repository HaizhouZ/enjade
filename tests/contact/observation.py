"""Queue observations on the simulation stream; export only after stepping."""
import numpy as np
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


class DeviceSeries:
    def __init__(self, source, capacity):
        self.values = gpu.empty((capacity, *source.shape), dtype=source.dtype)
        self.count = 0

    def append(self, source):
        self.values[self.count].copy_(source)
        self.count += 1

    def __len__(self):
        return self.count

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.values[:self.count].numpy(), dtype=dtype)


class InitialObservation:
    def __init__(self, solver, frames=200):
        state, body = solver.integration, solver.body_transition.data
        begin = int(state.integers.numpy()[0, Field.inertia])
        target = state.scalars[0, begin:begin + state.trial.numel()].view(state.trial.shape)
        sources = dict(initial_before=state.trial, initial_anchor=state.anchor,
                       initial_target=target, initial_body_before=body.trial,
                       initial_body_committed=body.committed, post_dat_trial=state.trial,
                       post_dat_anchor=state.anchor, post_dat_target=target,
                       first_outer_trial=state.trial, first_outer_anchor=state.anchor)
        self.series = {key: DeviceSeries(value, frames) for key, value in sources.items()}
        accept, prepare = solver.accept, solver.prepare_outer

        def save(prefix):
            for key, source in sources.items():
                if key.startswith(prefix):
                    self.series[key].append(source)

        def observed_accept(reset):
            if reset:
                save('initial_')
            result = accept(reset)
            if reset:
                save('post_dat_')
            return result

        def observed_prepare(first):
            result = prepare(first)
            if first:
                save('first_outer_')
            return result

        solver.accept, solver.prepare_outer = observed_accept, observed_prepare

    def export(self, soft):
        arrays = {key: np.asarray(series) for key, series in self.series.items()}
        arrays['initial_selected'] = arrays['initial_before']
        arrays['initial_body_selected'] = arrays['initial_body_before']
        error = float(abs(arrays['initial_before'][:, 0, :soft]
                          - arrays['initial_target'][:, 0, :soft]).max(initial=0))
        if error >= 1e-8:
            raise RuntimeError('Initial trial differs from target')
        if not np.array_equal(arrays['initial_target'], arrays['post_dat_target']):
            raise RuntimeError('Inertial target changed during initialization')
        return arrays, error


def defer_trajectory_observations(source):
    """Only replace trajectory logging, never tensors used by the solver."""
    source = 'from observation import DeviceSeries\n' + source
    for name in ('trial', 'anchor'):
        source = source.replace(
            f'{name}.append(solver.integration.{name}.numpy()[0].copy())',
            f'{name}.append(solver.integration.{name}[0])')
        source = source.replace(f'\n{name} = []\n',
            f'\n{name} = DeviceSeries(solver.integration.{name}[0], args.frames * 5)\n')
    source = source.replace('\ntrial, anchor = [], []\n',
        '\ntrial = DeviceSeries(solver.integration.trial[0], args.frames * 5)\n'
        'anchor = DeviceSeries(solver.integration.anchor[0], args.frames * 5)\n')
    source = source.replace('records, trial, anchor = [], [], []',
        'records = []\ntrial = DeviceSeries(solver.integration.trial[0], args.frames * 5)\n'
        'anchor = DeviceSeries(solver.integration.anchor[0], args.frames * 5)')
    for name in ('q', 'positions'):
        source = source.replace(f'{name} = [world.positions().copy()]',
            f'{name} = DeviceSeries(world.position_data, args.frames + 1)\n'
            f'{name}.append(world.position_data)')
        source = source.replace(f'{name}.append(world.positions().copy())',
                                f'{name}.append(world.position_data)')
    return source
