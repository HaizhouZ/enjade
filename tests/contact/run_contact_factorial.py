"""Run the complete fixed contact factorial; no initial/budget/AOT selectors."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from contact_factorial import CASES

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT/'tests/contact/run_al_initial_reproduction.py'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(out, extra):
    cmd = [str(ROOT/'.venv/bin/python'), str(ENTRY), '--output', str(out), *extra]
    with out.with_suffix('.log').open('x') as log:
        done = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    return done.returncode


def validate(out, expected):
    p = json.loads((out/'provenance.json').read_text())
    assert p['status'] == 'complete' and not p['changed_files'], out
    assert p['artifact_directory'] == str(ROOT/'build/native/artifacts')
    case = {k:v for k,v in p['cases'][0].items() if k != 'name'}
    assert case == expected, (out, 'actual conditions changed')
    for name, sha in p['files'].items():
        if '/build/native/' in name:
            assert digest(name) == sha, name
    rows = json.loads((out/'metrics.json').read_text())
    for row in rows:
        assert row['frames'] == 200 and row['counts']['pcg'] == 1000
        assert row['counts']['bulk_solves'] == 0
        assert row['selected_initial_target_max_difference_m'] < 1e-8
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    out = args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results/contact-checks'):
        p.error('Fresh contact-checks directory required')
    out.mkdir()
    expected_files = json.loads((ROOT/'results/contact-checks/native-fb-stiffness-target-20261104-002/provenance.json').read_text())['files']
    checked = {name:sha for name,sha in expected_files.items() if '/src/' in name or '/build/native/' in name}
    assert all(Path(name).is_file() and digest(name)==sha for name,sha in checked.items()), 'Source/AOT differ from positive control'
    (out/'pinned-inputs.json').write_text(json.dumps(checked,indent=2))
    (out/'matrix.json').write_text(json.dumps([dict(index=i, **asdict(f)) for i,f in enumerate(CASES)],indent=2))
    if run(out/'controls', ['--controls-only']):
        raise RuntimeError('Native/disabled control failed')
    control = json.loads((out/'controls/provenance.json').read_text())
    expected = {k:v for k,v in control['cases'][0].items() if k != 'name'}
    validate(out/'controls', expected)
    status = dict(started=time.time(), total=320, completed=0, failures=[], rows=[], controls='verified', workers=4)
    def save():
        (out/'progress.json.tmp').write_text(json.dumps(status,indent=2))
        (out/'progress.json.tmp').replace(out/'progress.json')
    save()
    # First verify existing successful corners, including exact frozen capture
    # oracles, before running any untested Cartesian combinations.
    positive = [i for i,f in enumerate(CASES) if f.recovery=='linear' and f.normal_carry and f.zero_birth and
                ((f.normal=='fb-stiffness' and f.tangent=='al' and not f.tangent_carry) or
                 (f.normal in ('fb','minmap') and f.tangent=='radial' and f.tangent_carry))]
    jobs = [(i,r) for r in (1,2) for i in range(len(CASES))]
    ordered = [(i,1) for i in positive]+[job for job in jobs if job not in [(i,1) for i in positive]]
    def execute(job):
        i,r=job; dest=out/f'case-{i:03d}-repeat-{r}'
        code=run(dest,['--factorial-case',str(i)])
        if code: return dict(index=i,repeat=r,error=f'exit {code}',path=str(dest))
        try:
            row=validate(dest,expected)[0]
            assert row['factor_index']==i and row['factors']==asdict(CASES[i])
            return dict(index=i,repeat=r,path=str(dest),**row)
        except Exception as e: return dict(index=i,repeat=r,error=repr(e),path=str(dest))
    for job in ordered[:len(positive)]:
        result=execute(job)
        status['rows'].append(result);status['completed']+=1
        if 'error' in result:
            status['failures'].append(result);save();raise RuntimeError('Positive corner guard failed')
        save(); print('RESULT',json.dumps(result),flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        remaining=iter(ordered[len(positive):])
        pending={pool.submit(execute,next(remaining)):None for _ in range(4)}
        while pending:
            future=next(as_completed(pending))
            del pending[future]
            result=future.result();status['rows'].append(result);status['completed']+=1
            if 'error' in result: status['failures'].append(result)
            save();print('RESULT',json.dumps(result),flush=True)
            job=next(remaining,None)
            if job is not None: pending[pool.submit(execute,job)]=None
    status['finished']=time.time()
    assert all(digest(name)==sha for name,sha in checked.items()), 'Production source/AOT changed'
    save()


if __name__=='__main__': main()
