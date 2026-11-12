"""Current native FB production replay; no experimental solver injection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['VERTEX_NATIVE_DIR'] = str(ROOT / 'build/native')
os.environ['VERTEX_KERNEL_LIBRARY'] = str(ROOT / 'build/native/artifacts')
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests/motosim')]

def write(path, obj):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(plan):
    changed = [p for p, digest in plan['source_hashes'].items() if sha(ROOT / p) != digest]
    if changed:
        raise RuntimeError(f'Source/AOT changed after plan creation: {changed}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--fb-production-batch',action='store_true')
    modes.add_argument('--fb-production-report',action='store_true')
    modes.add_argument('--controlled-clamp-case',help='Batch-owned native child case')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'results/contact-checks'):
        parser.error('Output must be under results/contact-checks')
    if args.controlled_clamp_case:
        from controlled_clamp import run
        run(out,args.controlled_clamp_case)
    else:
        from fb_production import batch,report
        (batch if args.fb_production_batch else report)(out)

if __name__=='__main__':main()
