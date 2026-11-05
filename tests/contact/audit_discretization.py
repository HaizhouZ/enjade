"""Offline native-row stiffness and nodal-history identities; no runtime edits."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def interpolation(snapshot, vertices):
    rows = snapshot['inputs']
    ids = rows[:, :4].copy().view(np.int32)
    w = np.zeros((len(rows), vertices), np.float64)
    for corner in range(4):
        valid = ids[:, corner] >= 0
        w[np.flatnonzero(valid), ids[valid, corner]] += rows[valid, 4 + corner]
    return w


def stiffness(snapshot, mass, soft, edge_base, face_base):
    rows, state = snapshot['inputs'], snapshot['state']
    w = interpolation(snapshot, len(mass))[:, :soft]
    n = state[:, 4:7].astype(np.float64)
    h = rows[:, 11:17][:, np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])].astype(np.float64)
    normal_k = np.einsum('ei,eij,ej->e', n, h, n)
    j = (w[:, :, None] * n[:, None, :]).reshape(len(rows), 3 * soft)
    gram = j.T @ (normal_k[:, None] * j)
    diagonal = np.einsum('ei,ei,ejk->ijk', w, w, h)
    local_max = np.linalg.eigvalsh(diagonal)[:, -1]
    # Same active branches/episode/normals, change ONLY accumulated k growth
    # back to initial k=1600. This counterfactual never enters a simulation.
    ratio = 1600 / state[:, 3].astype(np.float64)
    initial_diag = np.einsum('ei,ei,e,ejk->ijk', w, w, ratio, h)
    initial_max = np.linalg.eigvalsh(initial_diag)[:, -1]
    kinds = np.where(snapshot['keys'] < edge_base, 'V',
                     np.where(snapshot['keys'] < face_base, 'E', 'T'))
    names, counts = np.unique(np.char.add(kinds[:, 0], kinds[:, 1]), return_counts=True)
    active = np.any(rows[:, 8:11] != 0, axis=1)
    return dict(
        rows=len(rows), feature_counts=dict(zip(names.tolist(), counts.tolist())),
        active_rows=int(active.sum()),
        max_active_incidence=int(((w != 0) & active[:, None]).sum(axis=0).max()),
        stiffness_min_N_per_m=float(state[:, 3].min()),
        stiffness_max_N_per_m=float(state[:, 3].max()),
        max_local_contact_eigenvalue_N_per_m=float(local_max.max()),
        max_initial_k_local_contact_eigenvalue_N_per_m=float(initial_max.max()),
        max_local_penalty_growth_eigenvalue_N_per_m=float(
            np.linalg.eigvalsh(diagonal - initial_diag)[:, -1].max()),
        max_local_contact_over_inertia=float((local_max / (mass[:soft] / .01**2)).max()),
        normal_gram_max_eigenvalue_N_per_m=float(np.linalg.eigvalsh(gram)[-1]),
        max_single_row_normal_eigenvalue_N_per_m=float(
            (normal_k * np.sum(j * j, axis=1)).max()),
        force_norm_sum_N=float(np.linalg.norm(rows[:, 8:11].astype(float), axis=1).sum()),
        history_norm_sum_N=float(np.linalg.norm(state[:, :3].astype(float), axis=1).sum()),
    ), gram


def history_change(old, new, vertices, soft):
    wo, wn = interpolation(old, vertices), interpolation(new, vertices)
    lo, ln = old['state'][:, :3].astype(float), new['state'][:, :3].astype(float)
    lookup = {tuple(key): i for i, key in enumerate(old['keys'])}
    shared_new = np.array([i for i, key in enumerate(new['keys']) if tuple(key) in lookup], int)
    shared_old = np.array([lookup[tuple(new['keys'][i])] for i in shared_new], int)
    born = np.ones(len(wn), bool)
    died = np.ones(len(wo), bool)
    born[shared_new], died[shared_old] = False, False
    support = (wn[shared_new] - wo[shared_old]).T @ lo[shared_old]
    state = wn[shared_new].T @ (ln[shared_new] - lo[shared_old])
    birth_death = wn[born].T @ ln[born] - wo[died].T @ lo[died]
    total = wn.T @ ln - wo.T @ lo
    residual = total - support - state - birth_death
    if abs(residual).max(initial=0) > 1e-10:
        raise RuntimeError('Nodal history identity failed')
    result = dict(shared_keys=len(shared_new), new_keys=int(born.sum()),
                  retired_keys=int(died.sum()), decomposition_max_residual_N=float(abs(residual).max()),
                  meaning='Key-based algebra, not identification of transported history sources')
    for name, value in [('total', total), ('interpolation', support),
                        ('row_state', state), ('birth_death', birth_death)]:
        result[name + '_soft_l2_N'] = float(np.linalg.norm(value[:soft]))
        result[name + '_max_soft_node_N'] = float(np.linalg.norm(value[:soft], axis=1).max())
    return result


def verify_publication(source, provenance):
    """Check bytes outside the intended response intervention on saved states."""
    checks = []
    for arm in ('neutral', 'continuous'):
        count = changed = 0
        for path in sorted((source / arm).glob('*-before.npz')):
            published = path.with_name(path.name.replace('-before', '-published'))
            for filename in (path, published):
                if sha(filename) != provenance['outputs'][str(filename.relative_to(source))]:
                    raise RuntimeError('Publication snapshot hash changed')
            before, after = np.load(path), np.load(published)
            for key in ('slots', 'state', 'keys', 'data', 'seen', 'trial', 'anchor'):
                if before[key].tobytes() != after[key].tobytes():
                    raise RuntimeError(f'Publication changed {key}: {path}')
            a, b = before['inputs'], after['inputs']
            if a[:, :8].tobytes() != b[:, :8].tobytes() or a[:, 17:].tobytes() != b[:, 17:].tobytes():
                raise RuntimeError('Publication changed geometry/recovery inputs')
            if arm == 'neutral' and a.tobytes() != b.tobytes():
                raise RuntimeError('Neutral publication is not bitwise identical')
            changed += int(np.count_nonzero(np.any(a[:, 8:17] != b[:, 8:17], axis=1)))
            count += 1
        checks.append(dict(arm=arm, snapshots=count, changed_response_rows=changed,
                           history_geometry_trial_anchor_unchanged=True))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source, output = args.run.resolve(), args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT / 'results/contact-checks'):
        parser.error('Require a fresh output under results/contact-checks')
    p = json.loads((source / 'provenance.json').read_text())
    summary = json.loads((source / 'summary.json').read_text())
    if p['status'] != 'complete' or p['changed_files'] or not summary[0]['bitwise_equal_native']:
        raise RuntimeError('Source run lacks complete native neutrality')
    fixture = Path(__file__).with_name('fixtures') / 'curved-split.npz'
    model = np.load(fixture)
    mass = model['particle_mass'].astype(float)
    soft = int(np.count_nonzero(model['vertex_body'] < 0))
    edge_base = len(mass)
    face_base = edge_base + len(model['surface_edge_indices'])
    output.mkdir()
    inputs = {str(Path(__file__).resolve()): sha(Path(__file__)), str(fixture.resolve()): sha(fixture)}
    snapshots, growth, transitions = [], [], []
    matrices = {}
    for before in sorted((source / 'neutral').glob('*-before.npz')):
        prefix = before.name.removesuffix('-before.npz')
        after = before.with_name(prefix + '-after.npz')
        for path in (before, after):
            if sha(path) != p['outputs'][str(path.relative_to(source))]:
                raise RuntimeError('Source snapshot changed')
            inputs[str(path)] = sha(path)
        a, b = np.load(before), np.load(after)
        if not np.array_equal(a['slots'], b['slots']) or len(a['slots']) != len(b['slots']):
            raise RuntimeError('Endpoint snapshot extent or row order differs')
        if not len(a['slots']):
            continue
        report, gram = stiffness(a, mass, soft, edge_base, face_base)
        snapshots.append(dict(snapshot=prefix, **report))
        if prefix == 'f180-o1':
            matrices[prefix + '_normal_gram'] = gram
        delta = b['state'][:, 3].astype(float) - a['state'][:, 3]
        zero_recovered = ~np.any(b['state'][:, :3] != 0, axis=1)
        growth.append(dict(snapshot=prefix, max_increment_N_per_m=float(delta.max()),
                           sum_increment_N_per_m=float(delta.sum()),
                           growing_rows_with_zero_recovered_force=int(np.count_nonzero(
                               (delta > 0) & zero_recovered))))
        frame, outer = int(prefix[1:4]), int(prefix[-1])
        following = before.with_name(f'f{frame:03}-o{outer + 1}-before.npz')
        if outer < 5 and following.exists():
            transitions.append(dict(snapshot=prefix, **history_change(
                b, np.load(following), len(mass), soft)))
    result = dict(
        runtime='No simulation; FP64 offline reconstruction only',
        caveats=['Contact/inertia ratio excludes membrane and bending stiffness.',
                 'Normal Gram restricts rigid coordinates; it is the soft principal block.',
                 'Snapshots sample seven frames, not all 1000 outer iterations.',
                 'History key decomposition cannot label its row-state term as normal transport.',
                 'No measurement here is a physical acceptance or unique-cause proof.'],
        publication_checks=verify_publication(source, p),
        soft_vertices=soft, snapshots=snapshots, endpoint_growth=growth, refresh_changes=transitions,
        inputs=inputs)
    (output / 'audit.json').write_text(json.dumps(result, indent=2))
    np.savez_compressed(output / 'matrices.npz', **matrices)
    print(output / 'audit.json')


if __name__ == '__main__':
    main()
