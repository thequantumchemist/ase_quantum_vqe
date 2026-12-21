"""Energy added when FALCON retrains the surrogate (H3+ runs written by h3p_md.py).

Paper: Supporting Information, Table S12 (energy budget of the H3+ runs).
Total energy E_tot = E_pot + E_kin per step, with E_kin from ASE's temperature (all 3N = 9 degrees
of freedom). Its change is compared between steps with a VQE call (the surrogate is retrained and
the potential changes under the molecule) and all other steps (thermostat only).
Usage: python h3p_energy_jumps.py pl_f0.1 pl_f0.05
"""
import sys
import numpy as np
from ase import units
from runio import h3p_files

for p in sys.argv[1:] or ["pl_f0.1", "pl_f0.05"]:
    jumps, other, injected, bias = [], [], [], []
    for f in h3p_files(p):
        z = np.load(f)
        ek = 0.5 * 9 * units.kB * z["tkin"].astype(float)
        dE = np.diff(z["epot"].astype(float) + ek); call = z["ref_call"][1:].astype(bool)
        jumps += list(dE[call]); other += list(dE[~call]); injected.append(dE[call].sum())
        idx = z["eval_idx"]; bias += list((z["epot"][idx] - z["epot_exact"])[z["ref_call"][idx] == 0])
    jumps, other = np.array(jumps), np.array(other)
    print(f"{p}: dE_tot at VQE-call steps {1000 * jumps.mean():+.2f} meV (n = {len(jumps)}, "
          f"{100 * np.mean(jumps > 0):.0f}% positive); other steps {1000 * other.mean():+.4f} meV; "
          f"added per 10 ps run {np.mean(injected):+.3f} eV; surrogate minus exact energy {1000 * np.mean(bias):+.2f} meV")
