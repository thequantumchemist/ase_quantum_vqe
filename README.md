# ase-quantum-vqe — VQE energies, forces, and dipoles in ASE

ASE calculators that make energies, forces, and dipole moments from the variational quantum eigensolver
(ADAPT-VQE) available in the [Atomic Simulation Environment](https://wiki.fysik.dtu.dk/ase/).
Existing ASE scripts for geometry optimization, minima hopping, vibrational and IR analysis, JEDI strain
analysis, and molecular dynamics run on VQE by changing one line.

![ase-quantum-vqe](https://raw.githubusercontent.com/thequantumchemist/ase_quantum_vqe/main/docs/assets/banner.png)

**Documentation, tutorials and manual: https://thequantumchemist.github.io/ase_quantum_vqe/**

| Calculator | Module | Forces | Execution |
| --- | --- | --- | --- |
| `QiskitVQECalculator` | `ase_quantum_vqe.qiskit_vqe_calculator` | central finite differences (6N+1 VQE solves) | exact statevector, sampled (qiskit-aer), IBM Quantum |
| `PennyLaneAdaptVQECalculator` | `ase_quantum_vqe.pennylane_calculator` | analytic, −⟨ψ\|∂H/∂R\|ψ⟩ (one VQE solve) | exact statevector, finite shots |
| `PySCFCalculator` | `ase_quantum_vqe.utils.pyscf` | finite differences or analytic | classical reference (HF, CCSD, FCI) in the same active space |
| `DistanceGPR` | `ase_quantum_vqe.surrogates` | exact derivative of the surrogate energy | force-trained Gaussian process for FALCON active learning |

The package is installed as `ase-quantum-vqe` and imported as `ase_quantum_vqe`. It accompanies the
Application Note *ase-quantum-vqe: Variational Quantum Eigensolver Forces for Atomistic Simulation Workflows*
(W. Dononelli, submitted to J. Chem. Inf. Model.; earlier version: preprint arXiv:2602.02695). All scripts and
data for its figures and tables, including the Supporting Information, are in [`paper/`](https://github.com/thequantumchemist/ase_quantum_vqe/tree/main/paper).

---

## Installation

ase-quantum-vqe is available on [PyPI](https://pypi.org/project/ase-quantum-vqe/). A fresh environment
avoids conflicts with older Qiskit installations (Qiskit Nature currently requires Qiskit < 2.0):

    python -m venv ase-vqe && source ase-vqe/bin/activate     # or: conda create -n ase-vqe python=3.12
    pip install "ase-quantum-vqe[all]"           # latest release
    pip install "ase-quantum-vqe[all]==1.2.0"    # version described in the paper

The extras `pennylane`, `aer`, `falcon` and `jedi` install the optional backends and tools separately, for
example `pip install "ase-quantum-vqe[pennylane]"`. The development version is installed with
`pip install "ase-quantum-vqe[all] @ git+https://github.com/thequantumchemist/ase_quantum_vqe.git"`. In Python, the package is imported with an
underscore:

```python
import ase_quantum_vqe
from ase_quantum_vqe.pennylane_calculator import PennyLaneAdaptVQECalculator
```

Or from a clone, with only the parts you need:

    git clone https://github.com/thequantumchemist/ase_quantum_vqe.git
    cd ase_quantum_vqe
    pip install -e .              # Qiskit backend and PySCF reference
    pip install -e ".[pennylane]" # + PennyLane backend (analytic forces)
    pip install -e ".[aer]"       # + finite-shot sampling with qiskit-aer
    pip install -e ".[falcon]"    # + FALCON active learning (pins ASE <= 3.26)
    pip install -e ".[all]"       # everything, including JEDI, matplotlib, pytest

The versions used for the paper are listed in `requirements.txt`. `requirements-lock.txt` pins every
package of a tested environment (Python 3.12):

    pip install -r requirements-lock.txt
    pip install --no-deps -e .

**Platforms.** Tested on Linux with Python 3.12 and 3.13 (GitHub Actions). macOS should work, because all
dependencies provide macOS wheels, but is not tested. On Windows, use WSL, because PySCF does not support
Windows natively.

Check the installation with

    pytest -q tests

### Known issue with AGOX and NumPy 2

FALCON's default GPR model comes from AGOX. With NumPy 2, AGOX 3.11 stops during hyperparameter training
with `TypeError: only 0-dimensional arrays can be converted to Python scalars`. Until fixed upstream,
change one line in `agox/models/GPR/GPR.py`:

    P, grad_P = -float(P), -np.asarray(grad_P, dtype="float64")            # before
    P, grad_P = -float(np.squeeze(P)), -np.asarray(grad_P, dtype="float64") # after

The `DistanceGPR` surrogate in this package does not depend on AGOX.

---

## Quick start

```python
from ase.build import molecule
from ase.optimize import BFGS
from ase_quantum_vqe.qiskit_vqe_calculator import QiskitVQECalculator
# from ase_quantum_vqe.pennylane_calculator import PennyLaneAdaptVQECalculator

atoms = molecule("H2")
atoms.calc = QiskitVQECalculator(basis="sto3g")              # exact statevector simulator
# atoms.calc = PennyLaneAdaptVQECalculator(basis="sto-3g")   # analytic forces
BFGS(atoms).run(fmax=0.005)
print(atoms.get_potential_energy(), atoms.get_forces())
```

### Qiskit backend options

| `backend=` | Meaning |
| --- | --- |
| `'statevector'` (default) | exact expectation values; `shots` is ignored |
| `'aer_shots'` | finite-shot sampling with qiskit-aer (`shots` per measurement setting, optional `seed`) |
| `'aer'` | deprecated alias of `'statevector'`, kept so that old scripts give unchanged results |
| any other name | IBM Quantum backend via Qiskit Runtime (`ibmq_token`, `ibm_channel`, `ibm_instance`, `shots`, `resilience_level`) |

Other keywords: `coreorb` (frozen core orbitals), `delta` and `nfree` (finite-difference step in Å and
2- or 4-point stencil), `n_jobs` (parallel displaced solves), `optimizer_name` (`'SLSQP'`, `'COBYLA'`,
`'L_BFGS_B'`), `maxiter`, `vqe_eigenvalue` (ADAPT energy threshold).

**Hardware execution.** Qiskit Runtime now provides V2 primitives, while `qiskit-algorithms` 0.3 expects
V1 estimators. The calculator wraps the Runtime `EstimatorV2` in a V1 adapter that transpiles circuits to
the backend and maps observables onto the qubit layout (`make_ibm_estimator`). The adapter is tested with
fake IBM backends (`qiskit_ibm_runtime.fake_provider`), not on real hardware. Finite-difference forces are
impractical with shot noise (see the paper); use the hardware path for energies or analytic gradients.

### PennyLane backend options

`coreorb`, `maxiter`, `conv_tol`, `optimizer_name` (`'BFGS'`/`'SLSQP'` for exact simulators,
`'ADAM'`/`'GradientDescent'` with shots), `vqe_eigenvalue` (ADAPT gradient threshold),
`adapt_max_operators`, `use_ADAPT_memory` (reuse the operator list and warm-start the parameters at
the next geometry), `shots`, and, for noise studies, `force_shots` with `seed` (parameters converged
exactly, forces estimated from finite samples). Analytic forces are exact derivatives of the energy only
for converged parameters; the defaults are chosen accordingly.

### Active learning for MD with FALCON

```python
from falcon_md.otf_calculator import FALCON
from falcon_md.utils.langevin import Langevin
from ase_quantum_vqe.surrogates import DistanceGPR

atoms.calc = FALCON(model=DistanceGPR(use_forces=True), calc=vqe_calc,
                    training_data=initial_frames, train_start=2, train_log=False,
                    accuracy_e=0.05, accuracy_f=0.1)
```

A surrogate trained on energies and selected by energy uncertainty alone can predict accurate energies but
very wrong forces, which heats the system; train on forces and set a force threshold (`accuracy_f`).
`DistanceGPR` uses interatomic distances as features and suits small molecules with a fixed atom order.

---

## Changes in version 1.2.0

* Available on PyPI as `ase-quantum-vqe` (`pip install "ase-quantum-vqe[all]"`); the import name
  `ase_quantum_vqe` is unchanged, so existing scripts keep working.
* Python 3.13 supported and tested (the `[aer]` extra uses qiskit-aer 0.16 or 0.17 there, because 0.15 has
  no wheels for Python 3.13).
* `requirements-lock.txt` with every dependency pinned; CI tests Python 3.12, 3.13, and the locked versions.
* `paper/`: H₃⁺ MD validation (exact FCI versus FALCON with VQE forces, 10 × 10 ps per setting),
  timings of MD driven directly by VQE, control runs for the H₂ surrogate, and the archived data of all of
  them. The analysis scripts read the archived runs, so every MD table and figure can be regenerated
  without new calculations.

## Changes in version 1.1.0

* New PennyLane backend with analytic forces; ADAPT-VQE now re-optimizes all parameters after each added
  operator and converges them with BFGS (the 1.0 version selected the same operator repeatedly and stopped
  after five gradient-descent steps).
* Qiskit backend: `backend='statevector'` (exact, default) and `backend='aer_shots'` (real sampling);
  `'aer'` was always exact and is now a deprecated alias. Fixed the sign of forces with `nfree=4`.
  Runtime path updated to the current Qiskit Runtime (channels, V2 primitives via an adapter).
* `PySCFCalculator`: `method='fci'` counted the nuclear repulsion twice and ignored `coreorb`; it now uses
  CASCI with all non-core orbitals active. Open shells use ROHF. Optional analytic forces (`forces='analytic'`).
* New `DistanceGPR` surrogate for FALCON with force training and force uncertainty.
* Scripts and data for every figure and table of the paper in `paper/`; tests in `tests/`.
* Documentation site with seven tutorials (`docs/`, `tutorials/`), built with Zensical and deployed to GitHub Pages.

## Citation

See `CITATION.cff`. Please cite the article and the software release (Zenodo DOI in `CITATION.cff`), and in addition the preprint:

W. Dononelli, *Integration of Variational Quantum Algorithms into Atomistic Simulation Workflows*, arXiv:2602.02695 (2026). https://arxiv.org/abs/2602.02695

```bibtex
@misc{dononelli2026integration,
  author        = {Dononelli, Wilke},
  title         = {Integration of Variational Quantum Algorithms into Atomistic Simulation Workflows},
  year          = {2026},
  eprint        = {2602.02695},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2602.02695}
}
```

## License

GPL-3.0, see `LICENSE`.
