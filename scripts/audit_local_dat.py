"""Count exact DAT input changes on native sweeps; diagnostic, not a scheduler.

Host readbacks are intentional and no timings are reported. Reference/candidate
identity is fixed only for each original captured sweep. Production is unchanged.
"""

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from throughput import Work
from vertex_lab.tile_worlds import make_world_stage


def audit(frame):
    work = Work(Path(f"data/native-probes/probe_{frame}/sweep.npz"))
    args = [value.unsqueeze(0) for value in work.args]
    ids = work.a["dat_candidates"][:, 1:].astype(np.int64)
    stages = {
        name: make_world_stage(
            1, work.n, args[0].shape[1], args[1].shape[1],
            args[5].shape[1], len(ids), name,
        )
        for name in ("local", "dat", "apply")
    }
    previous_input = None
    per_color = []
    for color in range(work.nc):
        before_local = work.args[3].cpu().numpy().copy()
        stages["local"](*args, color)
        dat_input = work.args[3].cpu().numpy().copy()
        local_changed = np.any(before_local != dat_input, axis=1)
        dirty = (
            np.ones(work.n, dtype=bool) if previous_input is None
            else np.any(previous_input != dat_input, axis=1)
        )
        affected = np.any(dirty[ids], axis=1)
        local_incident = np.any(local_changed[ids], axis=1)
        stages["dat"](*args, color)
        stages["apply"](*args, color)
        after = work.args[3].cpu().numpy()
        truncated = np.any(after != dat_input, axis=1)
        per_color.append(dict(
            color=color, all_candidates=len(ids),
            changed_input_candidates=int(affected.sum()),
            local_update_candidates=int(local_incident.sum()),
            changed_candidates_outside_local_update=int(
                (affected & ~local_incident).sum()
            ),
            dat_changed_vertices=int(truncated.sum()),
        ))
        previous_input = dat_input
    return dict(frame=frame, colors=per_color,
                total_candidate_evaluations=len(ids) * work.nc,
                input_changed_evaluations=sum(
                    row["changed_input_candidates"] for row in per_color))


if __name__ == "__main__":
    result = dict(
        scope="Frozen native single sweeps; input-dependency counts only, no speedup claim",
        first_color="All rows initialized; prior DAT apply changes included thereafter",
        frames=[audit(frame) for frame in (56, 110, 156)],
    )
    output = Path("results/local-dat-audit.json")
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(output.read_text())
