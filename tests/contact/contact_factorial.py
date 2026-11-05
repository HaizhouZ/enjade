"""Explicit source variants for the fixed contact-update factorial; no runtime API."""
from dataclasses import asdict, dataclass
from itertools import product
import ast
import copy
import hashlib
import json


@dataclass(frozen=True)
class Factors:
    normal: str
    tangent: str
    recovery: str
    normal_carry: bool
    tangent_carry: bool
    zero_birth: bool

    @property
    def disabled(self):
        return self.normal == 'native' and self.tangent == 'al' and self.recovery == 'endpoint' and not self.zero_birth


CASES = tuple(Factors(*row) for row in product(
    ('native', 'diagonal', 'fb-stiffness', 'fb', 'minmap'),
    ('al', 'radial'), ('endpoint', 'linear'), (False, True),
    (False, True), (False, True)))


def replace(source, old, new):
    assert source.count(old) == 1, (old[:100], source.count(old))
    return source.replace(old, new)


def verify_capture(namespace, source, prior, matrix, rhs):
    """Compare a frozen native input with the previously successful exact source."""
    import numpy as np
    tree = ast.parse(source)
    funcs = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name in ('relative', 'response', 'capture')]
    peer = dict(namespace)
    peer['current'] = copy.deepcopy(prior)
    peer['current']['al_keys'] = prior.get('factor_keys', set())
    peer['counts'] = dict(namespace['counts'])
    exec(compile(ast.Module(body=funcs, type_ignores=[]), '<verified-positive-capture>', 'exec'), peer)
    other_matrix, other_rhs = peer['capture']()
    errors = {}
    for name, left, right in [('matrix', matrix, other_matrix), ('rhs', rhs, other_rhs),
                              ('f', namespace['current']['f'], peer['current']['f']),
                              ('h', namespace['current']['h'], peer['current']['h'])]:
        scale = max(1.,float(abs(right).max(initial=0)))
        error = float(abs(left-right).max(initial=0))
        assert error <= 8*np.finfo(np.float32).eps*scale, (name,error,scale)
        errors[name] = error
    namespace['current']['record']['positive_capture_oracle'] = errors


def build(stage, number):
    f = CASES[number]
    # Full, previously verified minmap source is the common superset. Removing
    # blocks here creates standalone explicit source; no runtime string dispatch.
    source = (stage/'fb_minmap.py').read_text()
    begin = source.index('import vertex_lab.solver.coupled_contact as contact\n')
    end = source.index('\n\nroot = ', begin)
    if f.normal != 'minmap':
        source = source[:begin]+source[end:]
    if f.tangent == 'al':
        begin = source.index('        normal_lam = lam[:, 0].copy()\n')
        end = source.index('        current.update(f=f.copy()', begin)
        source = source[:begin]+source[end:]
        begin = source.index("    if args.mode in ('reconstructed', 'normal', 'shared'):\n        basis = current['tangent_frame']")
        end = source.index('    records.append(rec)', begin)
        source = source[:begin]+source[end:]
    # Every outer begins from physical history. The explicit birth mask and carry
    # independently select only the inputs they own.
    source = replace(source, '        lam[:, 0] = 0\n',
                     '        lam[:, 0] = np.sum(normal*state[:, :3], axis=1)/(dt*dt)\n')
    marker = '        f, h = response(q, kn, kt, True)\n'
    births = '''        factor_keys = [(0, int(a), int(b)) for a, b in history.keys.numpy()[0][:, slots].T]
        factor_keys += [(1, int(a), int(b)) for a, b in pairs]
        prior_keys = current.get('factor_keys', set()) if len(records) % 5 else set()
        born = np.asarray([key not in prior_keys for key in factor_keys], dtype=bool)
        current['factor_keys'] = set(factor_keys)
        rec['birth_rows'] = int(born.sum())
'''
    # The earlier normal-zero AL-tangent experiment zeroed the copied physical
    # force before its AL response. Preserve this exact policy for that corner.
    zero_physical = f.zero_birth and (f.tangent == 'al' or f.normal in ('native', 'diagonal', 'fb-stiffness'))
    if zero_physical:
        births += "        rec['zero_seed_change_N'] = float(abs(state[born, :3]).max(initial=0))\n        state[born, :3] = 0\n"
    source = replace(source, marker, births+marker)
    normal_seed = '        physical_seed = lam[:, 0].copy()\n'
    if f.zero_birth:
        source = replace(source, normal_seed, '        lam[born, 0] = 0\n'+normal_seed)
    if not f.normal_carry:
        source = replace(source, "        previous = current.get('normal_internal', {}) if len(records) % 5 else {}\n", '        previous = {}\n')
    if f.tangent == 'radial':
        source = replace(source, '        local_lam = np.zeros_like(local_gap)\n',
                         '        local_lam = np.einsum(\'mab,mb->ma\', frame, state[:, :3])/(dt*dt)\n')
        marker = '        tangent_seed = local_lam[:, 1:].copy()\n'
        if f.zero_birth:
            source = replace(source, marker, '        local_lam[born, 1:] = 0\n'+marker)
        if not f.tangent_carry:
            source = replace(source, "        previous_tangent = current.get('tangent_internal', {}) if len(records) % 5 else {}\n", '        previous_tangent = {}\n')
    if f.normal == 'native':
        source = replace(source, "    kn = rho if args.mode in ('normal', 'shared') else state[:, 3]\n", '    kn = state[:, 3]\n')
    pivot = '        old_f, old_h = f.copy(), h.copy()\n'
    if f.normal in ('native', 'diagonal'):
        override = '''        rf = np.sum(normal*f, axis=1)
        rh = np.einsum('mi,mij,mj->m', normal, h, normal)
'''
        source = replace(source, pivot, override+pivot)
    elif f.normal == 'fb-stiffness':
        override = '''        candidate_K = (omega.ravel()**2/D).reshape(-1, 3)[:, 0]
        al_normal = np.maximum(np.float32(0), np.sum(normal*state[:, :3], axis=1)-candidate_K*gap[:, 0])
        rf = al_normal*state[:, 7]
        rh = np.where(al_normal > 0, candidate_K, np.float32(0))*state[:, 7]
'''
        source = replace(source, pivot, override+pivot)
    # Endpoint switch means exactly native endpoint force, not a new endpoint
    # evaluation of frozen FB/minmap coefficients or a mismatched AL stiffness.
    if f.recovery == 'endpoint':
        marker = "        if args.update == 'linear':\n"
        source = replace(source, marker,
                         "        force = actual.copy()\n        fn = np.maximum(np.einsum('mi,mi->m', force, normal), np.float32(0))\n"+marker)
        source = replace(source, '        mesh[0, slots, 7] = np.where(fn[:size] > 0, 1, state[:size, 7]*np.float32(.9))\n', '')
    source = source.replace('tangent_assembly="radial-FB"', 'tangent_assembly='+repr(f.tangent))
    source = source.replace("normal_stiffness='min-map'", 'normal_stiffness='+repr(f.normal))
    # Pin actual selected switches in the executable and check argv, before any
    # Simulation is constructed. This is evidence, not inferred from filenames.
    identity = asdict(f)
    source = replace(source, 'args = p.parse_args()\n',
                     'args = p.parse_args()\nFACTOR_CONFIG = '+repr(identity)+'\n'
                     +'assert args.update == '+repr(f.recovery)+'\n'
                     +"assert args.tangent == 'al' and args.bookkeeping == 'native'\n")
    golden = None
    if f.recovery == 'linear' and f.normal_carry and f.zero_birth:
        if f.normal == 'fb-stiffness' and f.tangent == 'al':
            golden = 'al_fb_stiffness.py'
        elif f.normal in ('fb', 'minmap') and f.tangent == 'radial' and f.tangent_carry:
            golden = 'fb_zero.py' if f.normal == 'fb' else 'fb_minmap.py'
    if golden:
        source = replace(source, 'def capture():\n',
                         'def capture():\n    import copy\n    prior_capture = copy.deepcopy(current)\n')
        source = replace(source, '    return matrix, rhs\n',
                         '    from contact_factorial import verify_capture\n'
                         + '    verify_capture(globals(), (root/'+repr(golden)+').read_text(), prior_capture, matrix, rhs)\n'
                         + '    return matrix, rhs\n')
    ast.parse(source)
    path = stage/'factorial.py'
    path.write_text(source)
    (stage/'factors.json').write_text(json.dumps(dict(index=number, **identity,
        generated_sha256=hashlib.sha256(source.encode()).hexdigest()), indent=2))
    return path
