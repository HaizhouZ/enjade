"""Offline affine-graph reference; not a runtime or a GPU performance test."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def evaluate_graph(caps, parent, offset, gain):
    """Solve one selected functional graph, including all current caps."""
    result = np.full(len(caps), np.nan)
    for start in range(len(caps)):
        if np.isfinite(result[start]):
            continue
        path, visited = [], {}
        node = start
        while node >= 0 and not np.isfinite(result[node]) and node not in visited:
            visited[node] = len(path)
            path.append(node)
            node = parent[node]
        if node in visited:
            cycle = path[visited[node] :]
            # Scalar reference only; parallel prefix evaluation is not implemented.
            for root in cycle:
                b, r, upper = np.longdouble(0), np.longdouble(1), caps[root]
                current = root
                for _ in cycle:
                    upper = min(upper, b + r * caps[current])
                    b += r * offset[current]
                    r *= gain[current]
                    current = parent[current]
                if r < 1:
                    upper = min(upper, b / (1 - r))
                result[root] = upper
            path = path[: visited[node]]
        for node in reversed(path):
            result[node] = caps[node]
            if parent[node] >= 0:
                result[node] = min(
                    result[node], offset[node] + gain[node] * result[parent[node]]
                )
    return result


def violation(x, edges):
    return max((x[i] - b - r * x[j] for i, j, b, r in edges), default=0.0)


def solve(caps, edges, tolerance=2e-12, max_policies=1000):
    """Upper-bound policy evaluation; only return a checked candidate."""
    upper = np.asarray(caps, dtype=float).copy()
    for iteration in range(max_policies):
        parent = np.full(len(upper), -1, dtype=int)
        offset = np.zeros(len(upper))
        gain = np.zeros(len(upper))
        best = upper.copy()
        for i, j, b, r in edges:
            value = b + r * upper[j]
            if value <= best[i]:
                best[i], parent[i], offset[i], gain[i] = value, j, b, r
        candidate = evaluate_graph(upper, parent, offset, gain)
        assert np.all(candidate >= 0)
        assert np.all(candidate <= upper + tolerance)
        upper = candidate
        if violation(upper, edges) <= tolerance:
            return upper, iteration + 1
    raise RuntimeError("Policy budget exhausted; no result accepted")


def oracle(caps, edges):
    matrix = np.zeros((len(edges), len(caps)))
    rhs = np.empty(len(edges))
    for row, (i, j, b, r) in enumerate(edges):
        matrix[row, i] += 1
        matrix[row, j] -= r
        rhs[row] = b
    result = linprog(
        -np.ones(len(caps)),
        A_ub=matrix if len(edges) else None,
        b_ub=rhs if len(edges) else None,
        bounds=[(0, value) for value in caps],
        method="highs",
        options={
            "primal_feasibility_tolerance": 1e-9,
            "dual_feasibility_tolerance": 1e-9,
        },
    )
    assert result.success, result.message
    return result.x


def captured_bounds(path):
    data = json.loads(path.read_text())
    caps = np.ones(5)
    edges, original_rows = [], []
    for pair, coefficients in zip(data["pairs"], data["coefficients"]):
        kind, *vertices = pair
        owners = [v if v < 4 else 4 for v in vertices]
        for h in range(3 if kind == 0 else 4):
            a, b = (0, h + 1) if kind == 0 else (h // 2, 2 + h % 2)
            ca, cb = coefficients[4 + a], coefficients[4 + b]
            gap = 0.9 * coefficients[h]
            i, j = owners[a], owners[b]
            original_rows.append((i, j, gap, ca, cb))
            if ca < 0 and cb < 0:
                bound = gap / (-ca - cb)
                caps[i], caps[j] = min(caps[i], bound), min(caps[j], bound)
            elif ca < 0:
                edges.append((i, j, gap / -ca, cb / -ca))
            elif cb < 0:
                edges.append((j, i, gap / -cb, ca / -cb))
    return caps, edges, original_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--captured", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = []

    def check(name, caps, edges, expected=None, use_oracle=True):
        x, policies = solve(caps, edges)
        reference = oracle(caps, edges) if use_oracle else np.asarray(expected)
        error = float(np.max(np.abs(x - reference)))
        assert error < 2e-8, (name, error, x, reference)
        if expected is not None:
            np.testing.assert_allclose(x, expected, atol=2e-8, rtol=0)
        reports.append(
            dict(
                name=name,
                nodes=len(caps),
                edges=len(edges),
                policies=policies,
                max_violation=float(violation(x, edges)),
                oracle_error=error,
                acceptance=x.tolist()
                if len(caps) <= 8
                else [float(x.min()), float(x.max())],
            )
        )
        return x

    cycle = [(0, 1, 0, 1), (1, 0, 0, 1)]
    check("free-cycle", [1, 1], cycle, [1, 1])
    check("blocked-cycle", [1, 0.2], cycle, [0.2, 0.2])
    chain = [(i, i + 1, 0, 1) for i in range(1023)]
    caps = np.ones(1024)
    caps[-1] = 0.2
    check("long-chain", caps, chain, np.full(1024, 0.2))
    upper = caps.copy()
    for _ in range(2):
        old = upper.copy()
        for i, j, b, r in chain:
            upper[i] = min(upper[i], b + r * old[j])
    unsafe_upper_violation = float(violation(upper, chain))
    assert unsafe_upper_violation > 0.7
    check(
        "contracting-cycle", [1, 1], [(0, 1, 0.01, 0.9), (1, 0, 0.01, 0.9)], [0.1, 0.1]
    )
    check("zero-contracting-cycle", [1, 1], [(0, 1, 0, 0.9), (1, 0, 0, 0.9)], [0, 0])
    r = 1 - 1e-8
    check(
        "near-unit-cycle",
        [1, 1],
        [(0, 1, (1 - r) * 0.2, r), (1, 0, (1 - r) * 0.2, r)],
        [0.2, 0.2],
        use_oracle=False,
    )
    check("unequal-gain-free-cycle", [1, 1], [(0, 1, 0, 2), (1, 0, 0, 0.5)], [1, 0.5])
    caps, edges, rows = captured_bounds(args.captured)
    x = check("captured-gpu-stall", caps, edges, np.ones(5))
    min_slack = min(g + ca * x[i] + cb * x[j] for i, j, g, ca, cb in rows)
    assert min_slack >= 0
    random = np.random.default_rng(20261020)
    for case in range(200):
        count = int(random.integers(2, 65))
        caps = random.uniform(0, 1, count)
        edges = [
            (
                int(random.integers(count)),
                int(random.integers(count)),
                float(random.uniform(0, 0.2)),
                float(random.uniform(0.1, 2)),
            )
            for _ in range(4 * count)
        ]
        check(f"random-{case}", caps, edges)
    result = dict(
        tests=reports,
        upper_two_pass_violation=unsafe_upper_violation,
        captured_min_slack=float(min_slack),
        max_policies=max(r["policies"] for r in reports),
        max_oracle_error=max(r["oracle_error"] for r in reports),
        max_violation=max(r["max_violation"] for r in reports),
        scope="CPU mathematical prototype; no GPU implementation or timing claim",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "tests"}, indent=2))
    print(json.dumps(reports[:8], indent=2))


if __name__ == "__main__":
    main()
