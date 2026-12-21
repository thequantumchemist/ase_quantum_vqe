# Scripts and data for the paper

*ase-quantum-vqe: Variational Quantum Eigensolver Forces for Atomistic Simulation Workflows*
(W. Dononelli, Application Note, J. Chem. Inf. Model., submitted). An earlier version of this work is the
preprint arXiv:2602.02695.

Install the package with all extras first (see the top-level README), then run each script from its own
directory. Runtimes are for one CPU core unless stated otherwise. Numbers refer to the main text and to the
Supporting Information (S).

## Where each result comes from

| Paper item | Script | Archived data | Runtime |
| --- | --- | --- | --- |
| Table 2: H₂ (Qiskit, PennyLane) | `h2.py`, `h2_pennylane.py` | – | minutes |
| Table 2, Table S3, Figure S1: H₃⁺ minima hopping, vibrations, JEDI | `h3+.py` | – | hours |
| Table 2, Table S2: BeH₂ frequencies (ADAPT-VQE; FCI and CCSD) | `beh2_frequencies.py`, `beh2_reference.py` | – | hours, 18 cores; < 1 min |
| BeH₂ frequencies with PennyLane (optional, not in the paper) | `beh2_frequencies_pennylane.py` | – | several hours |
| Table S4: F₂ in a (2e, 2o) active space | `f2.py` | – | minutes |
| Table 2, Table S5: force accuracy and cost | `bench_forces.py` | `data/bench_forces_output.txt` | ~2 min |
| Table S6, Figure S2: sampling statistics of the force estimators | `noise_analysis/exact_variance.py`, `noise_analysis/plot_exact.py` | `data/noise/exact_variance.json` | ~3 min |
| Table S7, Figure S2 symbols: validation by sampling with qiskit-aer | `noise_analysis/sample_h2.py`, `noise_analysis/validate_fd_and_seed.py`, `noise_analysis/validate_analytic.py` | `data/noise/sampled_h2.json` | ~45 min |
| Table S8: geometry optimization with sampled forces | `noise_analysis/noisy_opt.py` (`SYS=H2` or `SYS=H3+`) | `data/noise/noisy_opt_*.json` | H₂ ~5 min; H₃⁺ ~2 min per run |
| Figure 2: H₂ MD, energy-trained versus force-controlled surrogate | `md_analysis/run_md_table.sh` (`h2_md.py`, then `plot_md_final.py 4072`) | `data/md/falcon_pl_2f.npz`, `nolog_*`, … | ~5 min |
| Table S9: surrogate model, training data and selection criterion | `md_analysis/summarize_control.py` | `data/md/*_s2.npz`, `falcon_pl_2_af10.npz` | seconds (archive) |
| Table 3 (H₂ rows), Table S10: 10 ps H₂ trajectories | `md_analysis/summarize_md.py` | `data/md/long_*.npz` | seconds (archive); ~30 min to rerun |
| Table 3 (H₃⁺ rows), Figure 3, Table S11: H₃⁺ MD, exact versus FALCON | `md_analysis/h3p_md.py` via `run_one.sh`; `summarize_h3p.py exact pl_f0.1 pl_f0.05`; `plot_h3p.py` | `data/md/h3p/*.npz` | seconds (archive); ~1 h per setting to rerun |
| Table S12: energy budget of the H₃⁺ runs | `md_analysis/h3p_energy_jumps.py pl_f0.1 pl_f0.05` | `data/md/h3p/*.npz`, `data/md/h3p/h3p_energy_jumps.txt` | seconds |
| Table 3, wall time of direct VQE MD | `md_analysis/direct_vqe_timing.py` (`SYSTEM=h2` or `h3p`, `REF=pennylane` or `qiskit`) | `data/md/timing/*.json` | ~2–7 min each |
| SI S1: equilibrium value of the reported temperature (100 ps, exact forces) | end of `md_analysis/run_md_table.sh` | `data/md/eq_s*.npz` | minutes |
| Figure S3: original FALCON setup (energy-trained, 100 ps, Qiskit) | `legacy/h2_ML_FALCON_MD.py` | – | hours |
| Offline test of surrogate settings (not in the paper) | `md_analysis/pseudo_al.py` | `data/md/pseudo_al.json` | ~2 min |
| BeH₂ trajectory (earlier version of the paper; not validated) | `beh2_md.py`, `beh2_md_distance_gp.py`, `validate_md_trajectory.py` | – | > 1 day, 18 cores |

All commands for the MD results are collected in `md_analysis/run_md_table.sh`. The analysis scripts
(`summarize_*.py`, `plot_*.py`, `h3p_energy_jumps.py`) read a run from the working directory if it exists
and otherwise from the archive in `data/md/`, so every MD table and figure can be regenerated without new
calculations:

    cd md_analysis
    python summarize_control.py                          # Table S9
    python summarize_md.py                               # Table 3 (H2), Table S10
    python summarize_h3p.py exact pl_f0.1 pl_f0.05       # Table 3 (H3+), Table S11
    python h3p_energy_jumps.py pl_f0.1 pl_f0.05          # Table S12
    python plot_md_final.py 4072                         # Figure 2
    python plot_h3p.py                                   # Figure 3

`noise_analysis/noise_forces_run.py` is an optional direct sampling benchmark; the paper uses the exact
variances from `exact_variance.py` instead.

## Archived data

`data/md/` holds every H₂ MD run used in Figure 2, Table 3 and Tables S9 and S10 as compressed NumPy archives (time,
predicted and exact energies, bond length, temperature, VQE-call flags, predicted and exact bond forces).
`md_analysis/runio.py` loads a run from a fresh `<name>.json` written by `h2_md.py` if present, otherwise
from the archive, so `plot_md_final.py 4072` and `summarize_md.py` reproduce the figure and tables without
rerunning anything. `data/md/h3p/` holds the H₃⁺ runs (exact FCI and FALCON at two force thresholds, ten
seeds each), and `data/md/timing/` the per-step timings of MD driven directly by VQE. `md_analysis/h2_fci_grid.json` is the exact H₂/STO-3G potential (PySCF FCI energies and
gradients on a dense grid) used to validate trajectories; `oracle.py` rebuilds it if it is missing.

## `h2_md.py` options (environment variables)

| Variable | Values | Meaning |
| --- | --- | --- |
| `MODE` | `falcon`, `direct` | FALCON active learning, or dynamics with exact forces |
| `REF` | `pennylane`, `qiskit`, `fci`, `oracle` | reference calculator (`oracle`: exact FCI spline, fast) |
| `MODEL` | `agox`, `distance` | FALCON's default AGOX GPR (energies) or `DistanceGPR` (energies and forces) |
| `GP_FORCES` | 1, 0 | train `DistanceGPR` on energies and forces (1, default) or on energies only (0) |
| `ACC_E`, `ACC_F` | eV, eV/Å | energy and force uncertainty thresholds (default 0.05, none) |
| `TRAIN_START`, `TRAIN_LOG` | int, 0/1 | initial VQE steps; FALCON's additional calls at steps 2ⁿ |
| `THERMO` | `falcon` | use FALCON's Langevin implementation in `direct` mode |
| `SEED`, `STEPS`, `OUT` | | random seed, number of 0.5 fs steps, output name |

All runs use Langevin dynamics at 600 K with a 0.5 fs time step and friction 0.002, as in the paper.
