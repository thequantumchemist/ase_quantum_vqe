"""Wall-clock cost of Langevin MD driven directly by VQE forces (no surrogate).

Paper: Table 3 (wall time of direct VQE MD) and Supporting Information, Section S1 (Timings).

Runs the same Langevin settings as h2_md.py / h3p_md.py for a short segment, with every step a
VQE force call, and reports the measured time per MD step. The cost of a full trajectory is this
time multiplied by the number of steps; the segment is long enough for the warm-started VQE
parameters to reach their steady-state cost.

Env: SYSTEM (h2 | h3p), REF (pennylane | qiskit), STEPS (default 200), SEED (default 1), OUT
"""
import os, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from ase import Atoms, units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from falcon_md.utils.langevin import Langevin

SYSTEM = os.environ.get("SYSTEM", "h2"); REF = os.environ.get("REF", "pennylane")
STEPS = int(os.environ.get("STEPS", 200)); SEED = int(os.environ.get("SEED", 1))
OUT = os.environ.get("OUT", f"direct_{SYSTEM}_{REF}")
T, DT, FRICTION = 600, 0.5, 0.002
CHARGE = 1 if SYSTEM == "h3p" else 0

if SYSTEM == "h2":
    atoms = Atoms("H2", positions=[[0.735, 0, 0], [0, 0, 0]])
else:   # equilateral minimum of H3+ (STO-3G)
    r = 0.9864
    atoms = Atoms("H3", positions=[[0, 0, 0], [r, 0, 0], [r / 2, r * np.sqrt(3) / 2, 0]])
atoms.center(vacuum=25.0)

if REF == "pennylane":
    from ase_quantum_vqe.pennylane_calculator import PennyLaneAdaptVQECalculator
    atoms.calc = PennyLaneAdaptVQECalculator(charge=CHARGE)
else:
    from ase_quantum_vqe.qiskit_vqe_calculator import QiskitVQECalculator
    atoms.calc = QiskitVQECalculator(backend="statevector", charge=CHARGE, n_jobs=1, vqe_eigenvalue=1e-7)

np.random.seed(SEED)
MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=np.random.default_rng(SEED)); Stationary(atoms)
t0 = time.time(); atoms.get_forces(); t_first = time.time() - t0      # first call: operator selection
dyn = Langevin(atoms, DT * units.fs, temperature_K=T, friction=FRICTION)
times = []; last = [time.time()]


def tick():
    now = time.time(); times.append(now - last[0]); last[0] = now


dyn.attach(tick, interval=1)
last[0] = time.time(); dyn.run(STEPS)
times = np.array(times[1:])          # first entry is the attach call at step 0
res = dict(system=SYSTEM, ref=REF, steps=STEPS, seed=SEED, first_call_s=t_first,
           mean_step_s=float(times.mean()), median_step_s=float(np.median(times)),
           last_half_mean_step_s=float(times[len(times) // 2:].mean()), step_s=times.tolist())
json.dump(res, open(f"{OUT}.json", "w"))
print(f"{OUT}: first call {t_first:.1f} s, mean {times.mean():.3f} s/step, median {np.median(times):.3f} s/step, "
      f"second half {res['last_half_mean_step_s']:.3f} s/step "
      f"-> 20000 steps (10 ps) = {20000 * times.mean() / 3600:.2f} h", flush=True)
