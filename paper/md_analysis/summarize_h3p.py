"""Summary of the H3+ Langevin MD runs (600 K, 10 ps): FALCON with VQE forces versus exact FCI dynamics.

Paper: Table 3 (H3+ rows) and Table S11. Reads h3p_<prefix>_s<seed>.npz written by h3p_md.py
(working directory, otherwise the archive ../data/md/h3p/).
Usage: python summarize_h3p.py exact pl_f0.1 [more prefixes]
Bond lengths are pooled over all three H-H distances and all trajectories. VQE calculations include
the steps of the preceding geometry optimization. Wall times are for this machine.
"""
import sys, glob, json
import numpy as np
from runio import h3p_files


def load(prefix):
    runs = []
    for f in h3p_files(prefix):
        z = np.load(f); m = json.loads(str(z["meta"])); runs.append((m, z))
    return runs


def angles(d):   # interior angles of the triangle from its three side lengths
    a, b, c = d[:, 0], d[:, 1], d[:, 2]
    return np.degrees(np.arccos(np.clip((a ** 2 + b ** 2 - c ** 2) / (2 * a * b), -1, 1)))


prefixes = sys.argv[1:] or ["exact", "pl_f0.1"]
print(f"{'setting':14s} {'runs':>4s} {'VQE calls':>16s} {'wall/run':>9s} {'<d> (A)':>8s} {'sd (A)':>7s} "
      f"{'<angle>':>8s} {'sd':>5s} {'<T> (K)':>10s} {'mean|dF|':>9s} {'max|dF|':>8s}")
for p in prefixes:
    runs = load(p)
    if not runs:
        continue
    d = np.concatenate([z["d"] for _, z in runs]); T = np.array([z["tkin"].mean() for _, z in runs])
    ang = angles(d)
    exact = runs[0][0]["mode"] == "direct"
    calls = [m["ref_calls"] + m["opt_calls"] for m, _ in runs]
    c = "-" if exact else f"{min(calls)}-{max(calls)} ({np.mean(calls):.1f})"
    w = np.mean([m["wall_s"] for m, _ in runs])
    if exact:
        mf = xf = "-"
    else:
        dF = [np.abs(z["f"][z["eval_idx"]] - z["f_exact"]) for _, z in runs]
        mf = f"{np.mean([x.mean() for x in dF]):.4f}"; xf = f"{max(x.max() for x in dF):.3f}"
    print(f"{p:14s} {len(runs):4d} {c:>16s} {w:8.0f}s {d.mean():8.4f} {d.std():7.4f} {ang.mean():8.2f} {ang.std():5.2f} "
          f"{T.mean():5.0f} +- {T.std(ddof=1) / np.sqrt(len(T)):3.0f} {mf:>9s} {xf:>8s}")
