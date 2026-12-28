"""Tabulate ST-FLIP comparison runs. Values are measured on unfiltered samples."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enjade.common.particle_diagnostics import ENERGY_STAGES, components  # noqa: E402


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def duration_windows(root, out, version):
    rows = []
    for tag in ("well00-duration125", version + "-duration125"):
        for case in ("pour", "still"):
            path = root / tag / case / "motion.csv"
            data = np.genfromtxt(path, delimiter=",", names=True)
            np.testing.assert_allclose(data["t"], np.arange(1, 3751) / 125)
            for lo in range(0, 30, 2):
                window = data[lo * 125 : (lo + 2) * 125]
                rows.append(
                    {
                        "run": tag,
                        "mode": case,
                        "dt_ms": 8,
                        "from_s": lo,
                        "to_s": lo + 2,
                        "final_in_cup": int(window["in_cup"][-1]),
                        "motion_mm_s": 1000 * np.sqrt(window["dxdt2"].mean()),
                        "envelope_std_mm": 1000 * window["surface_std"].mean(),
                    }
                )
    save(out / "duration.csv", rows)


def summarize(root, out, version):
    out.mkdir(parents=True)
    timeline = []
    energy = []
    for hz, original in [
        (125, "waterrest01-long"),
        (250, "waterrest01-long4"),
        (500, "well00-rest500"),
    ]:
        for tag, label in [
            (original, "pour"),
            (version + "-rest" + str(hz), "pour"),
            (version + "-rest" + str(hz), "still"),
            (version + "-nav" + str(hz), "pour"),
        ]:
            folder = root / tag / label
            raw = np.loadtxt(folder / "motion.csv", skiprows=1, delimiter=",")
            w = raw[raw[:, 0] > 10]
            assert np.isclose(raw[-1, 0], 12) and len(w) == 2 * hz
            row = {
                "run": tag,
                "mode": label,
                "dt_ms": 1000 / hz,
                "final_in_cup": int(w[-1, 1]),
                "motion_mm_s": 1000 * np.sqrt(np.mean(w[:, 7])),
                "speed_mm_s": 1000 * np.sqrt(np.mean(w[:, 5])),
                "envelope_std_mm": w[:, 9].mean() * 1000,
                "twice_centroid_above_bed_mm": 2000 * (w[:, 4].mean() - 0.0495),
            }
            timeline.append(row)
            if (folder / "energy.npy").exists():
                e = np.load(folder / "energy.npy")
                assert e.shape == (len(raw), len(ENERGY_STAGES), 8) and np.isfinite(e).all()
                for lo in (0, 2, 4, 6, 8, 10):
                    stats = e[lo * hz : (lo + 2) * hz].astype(float).mean(0)
                    for stage, a in zip(ENERGY_STAGES, stats, strict=True):
                        energy.append(
                            {
                                "run": tag,
                                "mode": label,
                                "dt_ms": 1000 / hz,
                                "from_s": lo,
                                "to_s": lo + 2,
                                "stage": stage,
                                **dict(
                                    zip(
                                        (
                                            "K_J",
                                            "U_J",
                                            "px",
                                            "py",
                                            "pz",
                                            "Lx",
                                            "Ly",
                                            "Lz",
                                        ),
                                        a,
                                        strict=True,
                                    )
                                ),
                            }
                        )
    save(out / "rest.csv", timeline)
    save(out / "energy.csv", energy)
    duration_windows(root, out, version)
    table = []
    for group in (
        "well00-full",
        version + "-full",
        "well00-suite",
        "well00-other",
        version + "-suite",
        version + "-resolution",
        version + "-ppc",
    ):
        for file in sorted((root / group).glob("*/report.json")):
            row = json.loads(file.read_text())
            cfg = row.pop("settings", None)
            if cfg is None:
                meta = json.loads(file.with_name("run.json").read_text())
                cfg = meta["settings"]
                row.update(case=meta["case"], particles=meta["particles"])
            for prefix in ("", "raw_"):
                data = row.pop(prefix + "depth_mm_p01_p50_p99", None)
                if data:
                    row.update(
                        {
                            prefix + "p" + str(q) + "_mm": v
                            for q, v in zip([1, 50, 99], data, strict=True)
                        }
                    )
            table.append(
                {
                    "group": group,
                    "fixture": file.parent.name,
                    "dt_ms": 1000 * cfg["dt"],
                    "dx_mm": 1000 * cfg["spacing"],
                    "dp_mm": 1000 * cfg["particle_spacing"],
                    **row,
                }
            )
    save(out / "experiments.csv", table)
    differences = []
    for prev in sorted((root / "well00-control").glob("*/samples.npz")):
        curr = root / (version + "-control") / prev.parent.name / prev.name
        with np.load(prev) as a, np.load(curr) as b:
            differences.append(
                {
                    "case": prev.parent.name,
                    **{
                        key: np.max(np.abs(a[key] - b[key]))
                        for key in ("q", "v", "pressure")
                    },
                }
            )
    save(out / "disabled.csv", differences)
    clusters = []
    for tag in ["well00-capture", version + "-capture"]:
        for case in ["pool", "drop", "gas"]:
            folder = root / tag / (case + "-125-6")
            dp = json.loads((folder / "report.json").read_text())["settings"][
                "particle_spacing"
            ]
            with np.load(folder / "samples.npz") as data:
                for t, q in zip(data["t"], data["q"], strict=True):
                    _, sizes = components(q, 2 * dp)
                    clusters.append(
                        {
                            "run": tag,
                            "case": case,
                            "t_s": t,
                            "components": len(sizes),
                            "largest": int(sizes.max()),
                            "singletons": int((sizes == 1).sum()),
                            "tracked_ml": len(q) * dp**3 * 1e6,
                        }
                    )
    save(out / "drops.csv", clusters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", default="well32")
    args = parser.parse_args()
    summarize(args.root, args.output, args.version)
