"""H3+ Langevin MD at 600 K: FALCON with VQE forces versus exact (FCI) dynamics.

Paper: Table 3 (H3+ rows), Figure 3, Tables S11 and S12.

MODE=falcon : FALCON on-the-fly learning with the distance GP, reference = REF (pennylane | qiskit | fci)
MODE=direct : Langevin MD driven directly by exact FCI forces (reference trajectory)
Env: MODE, REF, SEED, STEPS (default 20000 = 10 ps), ACC_E, ACC_F, GP_FORCES, EVAL, OUT

Both modes use FALCON's Langevin thermostat with np.random seeded by SEED and identical initial
velocities, so exact and FALCON runs with the same SEED start from the same state.
For FALCON runs, exact energies and forces are recomputed afterwards on every EVAL-th frame.
In the (2e, 3o) STO-3G space of H3+, CISD is FCI; its analytic gradients agree with central finite
differences of the FCI energy to better than 1e-6 eV/A.
"""
import os, time, warnings
warnings.filterwarnings("ignore")
import json
import numpy as np
from ase import Atoms, units
from ase.calculators.calculator import Calculator, all_changes
from ase.optimize.bfgslinesearch import BFGSLineSearch
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from pyscf import gto, scf, ci, lib

lib.num_threads(1)
MODE = os.environ.get("MODE", "falcon"); REF = os.environ.get("REF", "pennylane")
SEED = int(os.environ.get("SEED", 1)); STEPS = int(os.environ.get("STEPS", 20000))
EVAL = int(os.environ.get("EVAL", 10))
OUT = os.environ.get("OUT", f"h3p_{MODE}_{REF}_s{SEED}")
T, DT, FRICTION = 600, 0.5, 0.002
EPS = float(os.environ.get("ACC_E", 0.05)); ACC_F = float(os.environ.get("ACC_F", 0.1))
GP_FORCES = os.environ.get("GP_FORCES", "1") == "1"


class FCICalc(Calculator):
    """Exact H3+ (STO-3G) energy and analytic forces; reuses the molecule and the SCF density."""
    implemented_properties = ["energy", "forces"]

    def __init__(self):
        super().__init__(); self.mol = None; self.dm = None

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if self.mol is None:
            self.mol = gto.M(atom=[(s, p) for s, p in zip(atoms.get_chemical_symbols(), atoms.positions)],
                             basis="sto-3g", charge=1, unit="Angstrom", verbose=0)
        else:
            self.mol.set_geom_(atoms.positions, unit="Angstrom")
        mf = scf.RHF(self.mol); mf.conv_tol = 1e-11; mf.chkfile = None
        mf.kernel(dm0=self.dm); self.dm = mf.make_rdm1()
        mc = ci.CISD(mf); mc.conv_tol = 1e-10; mc.kernel()
        g = mc.nuc_grad_method().kernel()
        self.results["energy"] = mc.e_tot * units.Hartree
        self.results["forces"] = -g * units.Hartree / units.Bohr


NCALLS = [0]
VQE_WALL = [0.0]   # module-level: FALCON copies the calculator object


class Counting(Calculator):
    """Wraps the reference calculator and counts calls (one call = one VQE energy and force evaluation)."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, calc):
        super().__init__(); self.calc = calc

    def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        NCALLS[0] += 1; t0 = time.time()
        a = atoms.copy(); a.calc = self.calc
        self.results["energy"] = a.get_potential_energy(); self.results["forces"] = a.get_forces()
        VQE_WALL[0] += time.time() - t0


def reference():
    if REF == "pennylane":
        from ase_quantum_vqe.pennylane_calculator import PennyLaneAdaptVQECalculator
        return PennyLaneAdaptVQECalculator(charge=1)
    if REF == "qiskit":
        from ase_quantum_vqe.qiskit_vqe_calculator import QiskitVQECalculator
        return QiskitVQECalculator(backend="statevector", charge=1, n_jobs=1, vqe_eigenvalue=1e-7)
    return FCICalc()


def distances(a):
    return [a.get_distance(0, 1), a.get_distance(0, 2), a.get_distance(1, 2)]


np.random.seed(SEED)
mol = Atoms("H3", positions=[[0, 0, 0], [0.95, 0, 0], [0.45, 0.80, 0]]); mol.center(vacuum=25.0)
ref = Counting(reference()) if MODE == "falcon" else Counting(FCICalc())
mol.calc = ref
t_opt = time.time()
BFGSLineSearch(mol, trajectory=f"{OUT}_opt.traj", maxstep=0.1, logfile=None).run(fmax=0.05, steps=30)
t_opt = time.time() - t_opt; n_opt = NCALLS[0]
MaxwellBoltzmannDistribution(mol, temperature_K=T, rng=np.random.default_rng(SEED)); Stationary(mol)

from falcon_md.utils.langevin import Langevin
if MODE == "falcon":
    from falcon_md.otf_calculator import FALCON
    from ase_quantum_vqe.surrogates import DistanceGPR
    NCALLS[0] = 0; VQE_WALL[0] = 0.0
    mol.calc = FALCON(model=DistanceGPR(use_forces=GP_FORCES), calc=ref, train_start=2, train_log=False,
                      training_data=read(f"{OUT}_opt.traj@0:"), accuracy_e=EPS, accuracy_f=ACC_F,
                      td_filename=f"{OUT}_training.traj")
else:
    NCALLS[0] = 0; mol.calc = FCICalc()

dyn = Langevin(mol, DT * units.fs, temperature_K=T, friction=FRICTION)
log = {k: [] for k in ["epot", "d", "tkin", "ref_call", "pos", "f"]}
last = [0]


def record():
    log["epot"].append(float(mol.get_potential_energy()))
    log["d"].append(distances(mol))
    log["tkin"].append(float(mol.get_temperature()))
    log["ref_call"].append(int(NCALLS[0] > last[0])); last[0] = NCALLS[0]
    log["pos"].append(mol.positions.copy())
    log["f"].append(mol.get_forces().copy())


dyn.attach(record, interval=1)
t0 = time.time(); dyn.run(STEPS); wall = time.time() - t0

pos = np.array(log["pos"]); F = np.array(log["f"]); E = np.array(log["epot"])
if MODE == "falcon":     # exact reference on every EVAL-th frame
    idx = np.arange(0, len(pos), EVAL); exact = FCICalc(); Ex, Fx = [], []
    for i in idx:
        a = mol.copy(); a.positions = pos[i]; a.calc = exact
        Ex.append(a.get_potential_energy()); Fx.append(a.get_forces())
    Ex, Fx = np.array(Ex), np.array(Fx)
else:
    idx = np.arange(len(pos)); Ex, Fx = E, F
meta = dict(mode=MODE, ref=REF, seed=SEED, steps=STEPS, wall_s=wall, ref_calls=NCALLS[0], ref_wall_s=VQE_WALL[0],
            opt_calls=n_opt, opt_wall_s=t_opt,
            settings=dict(T=T, dt_fs=DT, friction=FRICTION, accuracy_e=EPS, accuracy_f=ACC_F, gp_forces=GP_FORCES,
                          train_start=2, train_log=False, eval_every=EVAL))
np.savez_compressed(f"{OUT}.npz", meta=np.array(json.dumps(meta)),
                    epot=E.astype(np.float32), d=np.array(log["d"], dtype=np.float32),
                    tkin=np.array(log["tkin"], dtype=np.float32), ref_call=np.array(log["ref_call"], dtype=np.int8),
                    f=F.astype(np.float32), eval_idx=idx.astype(np.int32),
                    epot_exact=np.asarray(Ex, dtype=np.float32), f_exact=np.asarray(Fx, dtype=np.float32))
dF = np.abs(F[idx] - Fx)
print(f"{OUT}: {STEPS} steps = {STEPS * DT / 1000:.2f} ps, wall = {wall:.0f} s (VQE part {VQE_WALL[0]:.0f} s), "
      f"VQE calls = {NCALLS[0]} (+{n_opt} in optimization), mean |dF| = {dF.mean():.4f}, max |dF| = {dF.max():.3f} eV/A, "
      f"max |dE| = {np.abs(E[idx] - Ex).max():.4f} eV, d range = {np.min(log['d']):.3f}..{np.max(log['d']):.3f} A",
      flush=True)
