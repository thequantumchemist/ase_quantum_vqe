"""Figure: H3+ Langevin MD at 600 K, FALCON with PennyLane VQE forces versus exact FCI dynamics.

Paper: Figure 3. Reads h3p_exact_s*.npz, h3p_pl_f0.1_s*.npz and h3p_pl_f0.05_s*.npz
(written by h3p_md.py) and writes h3p_validation.pdf/.png.
(a) distribution of all three H-H distances, (b) distribution of all three interior angles,
(c) cumulative VQE calculations during each FALCON trajectory, (d) temperature reported by ASE,
averaged over all trajectories of a setting in blocks of 0.5 ps.
"""
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from runio import h3p_files

# categorical slots 1-3 (validated for colour-vision deficiency); orange and aqua are below 3:1
# contrast, so every series also has its own line style and a legend
SETS = [("exact", "exact FCI", "#257de0", "-"),
        ("pl_f0.1", r"FALCON + VQE, $\varepsilon_F$ = 0.1 eV Å$^{-1}$", "#f47230", "--"),
        ("pl_f0.05", r"FALCON + VQE, $\varepsilon_F$ = 0.05 eV Å$^{-1}$", "#00b894", ":")]
INK, MUTED = "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False})


def load(prefix):
    return [np.load(f) for f in h3p_files(prefix)]


def angles(d):
    a, b, c = d[:, 0], d[:, 1], d[:, 2]          # d01, d02, d12
    cos = lambda x, y, z: np.clip((x ** 2 + y ** 2 - z ** 2) / (2 * x * y), -1, 1)
    return np.degrees(np.concatenate([np.arccos(cos(a, b, c)), np.arccos(cos(a, c, b)), np.arccos(cos(b, c, a))]))


fig, ax = plt.subplots(2, 2, figsize=(3.33, 3.6), layout="constrained")   # single journal column
ax = ax.ravel()
handles, labels = [], []
for prefix, label, col, ls in SETS:
    runs = load(prefix)
    if not runs:
        continue
    d = np.concatenate([z["d"] for z in runs])
    lw = 1.4 if prefix == "exact" else 1.1
    ax[0].hist(d.ravel(), np.linspace(0.75, 1.40, 66), density=True, histtype="step", color=col, ls=ls, lw=lw)
    ax[1].hist(angles(d), np.linspace(38, 82, 67), density=True, histtype="step", color=col, ls=ls, lw=lw)
    if prefix != "exact":
        for z in runs:
            t = np.arange(len(z["ref_call"])) * 0.5e-3                          # ps
            ax[2].step(t, np.cumsum(z["ref_call"]), where="post", color=col, ls=ls, lw=0.8, alpha=0.9)
    T = np.array([z["tkin"][1:].reshape(20, -1).mean(axis=1) for z in runs])   # 20 blocks of 0.5 ps
    tb = (np.arange(20) + 0.5) * 0.5
    ax[3].plot(tb, T.mean(axis=0), color=col, ls=ls, lw=lw, marker="o", ms=2)
    handles.append(Line2D([], [], color=col, ls=ls, lw=lw)); labels.append(f"{label} ({len(runs)} runs)")
ax[0].set_xlabel("H–H distance (Å)"); ax[0].set_ylabel("probability density"); ax[0].set_xlim(0.75, 1.35)
ax[1].set_xlabel("H–H–H angle (°)"); ax[1].set_ylabel("probability density"); ax[1].set_xlim(40, 82)
ax[2].set_xlabel("time (ps)"); ax[2].set_ylabel("VQE calculations"); ax[2].set_xlim(0, 10); ax[2].set_ylim(0, None)
ax[3].set_xlabel("time (ps)"); ax[3].set_ylabel("temperature (K)"); ax[3].set_xlim(0, 10)
ax[3].grid(axis="y", color="#e6e6e6", lw=0.6); ax[3].set_axisbelow(True)
fig.legend(handles, labels, loc="outside upper center", ncol=1, fontsize=6.5)
for a, l in zip(ax, "abcd"):
    a.text(-0.02, 1.03, f"({l})", transform=a.transAxes, fontweight="bold", color=INK, ha="right")
fig.savefig("h3p_validation.pdf"); fig.savefig("h3p_validation.png", dpi=300)
print("wrote h3p_validation.pdf/.png")
