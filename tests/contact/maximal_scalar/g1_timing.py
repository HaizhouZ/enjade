"""Time the eager FP64 reference against the same eager native G1 step."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from run import fr
from check_maximal_scalar_dat import G1, read, g1_live


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output
    out.mkdir(parents=True,exist_ok=False)
    model=json.loads(str(read(G1/'g1-old-joint-penetration-619b-check/model.npz')['metadata']))
    times=[]
    original=fr.Simulation.step
    def call(sim):
        start=perf_counter()
        result=original(sim)
        times.append(1000*(perf_counter()-start))
        return result
    fr.Simulation.step=call
    try:
        g1_live(out,model)
    finally:
        fr.Simulation.step=original
    assert len(times)==201
    (out/'timing.json').write_text(json.dumps({'joint_native_eager_ms':times[1:101],
                                               'scalar_host_eager_ms':times[101:]}))


if __name__=='__main__':
    main()
