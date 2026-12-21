## Installation

ase-quantum-vqe is available on [PyPI](https://pypi.org/project/ase-quantum-vqe/). A fresh environment
avoids conflicts with older Qiskit installations (Qiskit Nature currently requires Qiskit < 2.0):

```bash
python -m venv ase-vqe && source ase-vqe/bin/activate   # or: conda create -n ase-vqe python=3.12
pip install "ase-quantum-vqe[all]"           # latest release
pip install "ase-quantum-vqe[all]==1.2.0"    # version described in the paper
```

The extras `pennylane`, `aer`, `falcon` and `jedi` install the optional backends and tools separately,
for example `pip install "ase-quantum-vqe[pennylane]"`. The development version is installed with

```bash
pip install "ase-quantum-vqe[all] @ git+https://github.com/thequantumchemist/ase_quantum_vqe.git"
```

The package is installed as `ase-quantum-vqe` and imported as `ase_quantum_vqe`:

```python
import ase_quantum_vqe
from ase_quantum_vqe.pennylane_calculator import PennyLaneAdaptVQECalculator
```

Install only the parts you need from a clone of the repository:

```bash
git clone https://github.com/thequantumchemist/ase_quantum_vqe.git
cd ase_quantum_vqe
pip install -e .                # Qiskit backend and PySCF reference
pip install -e ".[pennylane]"   # + PennyLane backend (analytic forces)
pip install -e ".[aer]"         # + finite-shot sampling with qiskit-aer
pip install -e ".[falcon]"      # + FALCON active learning (pins ASE <= 3.26)
pip install -e ".[jedi]"        # + JEDI strain analysis
pip install -e ".[all]"         # everything, including matplotlib and pytest
```

`ase-quantum-vqe` requires Python 3.10 or later and depends on `numpy`, `scipy`, `ase` (3.26 or later),
`pyscf`, `joblib`, `qiskit` 1.4.4, `qiskit-algorithms` 0.3.1, `qiskit-nature` 0.7.2 and
`qiskit-ibm-runtime` 0.41.1. The versions used for the paper are listed in `requirements.txt`, and `requirements-lock.txt` pins every
package of a tested environment (Python 3.12):

```bash
pip install -r requirements-lock.txt
pip install --no-deps -e .
```

!!! info "Platforms"
    Tested on Linux with Python 3.12 and 3.13 (GitHub Actions). macOS should work, because all
    dependencies provide macOS wheels, but is not tested. On Windows, use WSL, because PySCF does not
    support Windows natively. On Python 3.13, the `[aer]` extra installs qiskit-aer 0.16 or 0.17,
    because 0.15 has no wheels for Python 3.13.

!!! note "ASE versions"
    FALCON and AGOX require ASE ≤ 3.26, while strainjedi 1.1 requires ASE ≥ 3.28. With `[all]`, ASE 3.26
    and strainjedi 1.0 are installed; the JEDI tutorial works with both strainjedi versions.

Check the installation:

```bash
pytest -q tests
```

!!! warning "AGOX and NumPy 2"
    FALCON's default GPR model comes from AGOX. With NumPy 2, AGOX 3.11 stops during hyperparameter
    training with `TypeError: only 0-dimensional arrays can be converted to Python scalars`. Until this
    is fixed upstream, change one line in `agox/models/GPR/GPR.py`:

    ```python
    P, grad_P = -float(np.squeeze(P)), -np.asarray(grad_P, dtype="float64")
    ```

    The `DistanceGPR` surrogate of this package does not depend on AGOX.
