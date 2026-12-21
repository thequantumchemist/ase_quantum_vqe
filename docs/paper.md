# Reproducing the paper

The [`paper/`](https://github.com/thequantumchemist/ase_quantum_vqe/tree/main/paper) folder of the
repository contains a script for every figure and table of *ase-quantum-vqe: Variational Quantum
Eigensolver Forces for Atomistic Simulation Workflows* and its Supporting Information (S), and the data of
all MD runs. [`paper/README.md`](https://github.com/thequantumchemist/ase_quantum_vqe/blob/main/paper/README.md)
lists the archived data for each item.

| Paper item | Script | Runtime |
|---|---|---|
| Table 2: H₂ validation (Qiskit, PennyLane) | `h2.py`, `h2_pennylane.py` | minutes |
| Table 2, Table S3, Figure S1: H₃⁺ minima hopping, vibrations, JEDI | `h3+.py` | hours |
| Table 2, Table S2: BeH₂ frequencies (ADAPT-VQE; FCI and CCSD) | `beh2_frequencies.py`, `beh2_reference.py` | hours; < 1 min |
| Table S4: F₂ in a (2e, 2o) active space | `f2.py` | minutes |
| Table 2, Table S5: force accuracy and cost | `bench_forces.py` | ~2 min |
| Table S6, Figure S2: sampling statistics | `noise_analysis/exact_variance.py`, `plot_exact.py` | ~3 min |
| Table S7: validation by sampling with qiskit-aer | `noise_analysis/sample_h2.py`, `validate_analytic.py` | ~45 min |
| Table S8: geometry optimization with sampled forces | `noise_analysis/noisy_opt.py` | minutes |
| Figure 2, Table 3 (H₂), Tables S9 and S10: H₂ MD | `md_analysis/run_md_table.sh` | ~30 min |
| Table 3 (H₃⁺), Figure 3, Tables S11 and S12: H₃⁺ MD | `md_analysis/run_md_table.sh` (`h3p_md.py`) | ~1 h per setting |
| Table 3: wall time of MD driven directly by VQE | `md_analysis/direct_vqe_timing.py` | minutes |
| Figure S3: original FALCON setup | `legacy/h2_ML_FALCON_MD.py` | hours |

All MD tables and figures can be regenerated from the archived runs in `paper/data/md/` without new
calculations:

```bash
cd paper/md_analysis
python summarize_control.py                      # Table S9
python summarize_md.py                           # Table 3 (H2), Table S10
python summarize_h3p.py exact pl_f0.1 pl_f0.05   # Table 3 (H3+), Table S11
python h3p_energy_jumps.py pl_f0.1 pl_f0.05      # Table S12
python plot_md_final.py 4072                     # Figure 2
python plot_h3p.py                               # Figure 3
```
