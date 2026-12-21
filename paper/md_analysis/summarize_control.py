"""Paper: Supporting Information, Table S9. Effect of the surrogate model and the selection criterion (H2, 600 K, 5000 steps, seed 2).

VQE calculations are new reference calls during the MD. The first initial step of the distance GP runs
coincides with the last geometry of the geometry optimization and is served from the calculator cache.
"""
import numpy as np
from scipy.optimize import minimize_scalar
import oracle
from runio import load_run

EMIN = minimize_scalar(oracle.energy, bounds=(0.6, 0.9), method="bounded").fun
ROWS = [("fingerprint GPR (energies)", "eps_E", "falcon_pl_2f"),
        ("fingerprint GPR (energies)", "eps_E, eps_F = 1.0", "falcon_pl_2_af10"),
        ("distance GP (energies)", "eps_E", "eonly_e0.05_finf_s2"),
        ("distance GP (energies)", "eps_E, eps_F = 0.1", "eonly_e0.05_f0.1_s2"),
        ("distance GP (energies and forces)", "eps_E", "nolog_e0.05_finf_s2"),
        ("distance GP (energies and forces)", "eps_E, eps_F = 0.1", "nolog_e0.05_f0.1_s2")]
print(f"{'model':34s} {'criterion':20s} {'VQE':>5s} {'mean|dF|':>9s} {'max|dF|':>8s} {'dEmax':>6s}")
for model, crit, name in ROWS:
    d = load_run(name)
    dF = np.abs(np.array(d["fz"]) - np.array(d["fz_exact"]))
    print(f"{model:34s} {crit:20s} {d['ref_calls']:5d} {dF.mean():9.3f} {dF.max():8.2f} {max(d['epot_exact']) - EMIN:6.2f}")
