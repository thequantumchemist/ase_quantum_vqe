#!/bin/sh
# Paper: all MD results (Figures 2 and 3, Table 3, Tables S9-S12). Runs H2 and H3+ Langevin MD (600 K, 0.5 fs, friction 0.002).
# Runtime on one core: ~30 s per 10 ps FALCON run, ~20 s per exact run, ~5 min for the energy-only run.

# Figure 2: energy-only FALCON (default AGOX GPR, as in the original setup) vs force-controlled distance GP
MODE=falcon REF=pennylane MODEL=agox SEED=2 OUT=falcon_pl_2f python h2_md.py
MODE=falcon REF=pennylane MODEL=agox SEED=1 OUT=falcon_pl_1 python h2_md.py
MODE=falcon REF=pennylane MODEL=distance TRAIN_START=2 TRAIN_LOG=0 ACC_E=0.05 ACC_F=0.1 SEED=2 OUT=nolog_e0.05_f0.1_s2 python h2_md.py
python plot_md_final.py 4072

# Table S9: effect of model and criterion (same initial conditions)
MODE=falcon REF=pennylane MODEL=agox ACC_F=1.0 SEED=2 OUT=falcon_pl_2_af10 python h2_md.py
MODE=falcon REF=pennylane MODEL=distance TRAIN_START=2 TRAIN_LOG=0 ACC_E=0.05 SEED=2 OUT=nolog_e0.05_finf_s2 python h2_md.py
# distance GP trained on energies only (isolates the effect of force training)
MODE=falcon REF=pennylane MODEL=distance GP_FORCES=0 TRAIN_START=2 TRAIN_LOG=0 ACC_E=0.05 SEED=2 OUT=eonly_e0.05_finf_s2 python h2_md.py
MODE=falcon REF=pennylane MODEL=distance GP_FORCES=0 TRAIN_START=2 TRAIN_LOG=0 ACC_E=0.05 ACC_F=0.1 SEED=2 OUT=eonly_e0.05_f0.1_s2 python h2_md.py
python summarize_control.py

# Table 3 (H2 rows) and Table S10: 10 ps, ten seeds each
for s in 1 2 3 4 5 6 7 8 9 10; do
  MODE=direct REF=oracle THERMO=falcon SEED=$s STEPS=20000 OUT=long_exact_s$s python h2_md.py
  MODE=falcon REF=pennylane MODEL=distance TRAIN_START=2 TRAIN_LOG=0 ACC_E=0.05 ACC_F=0.1 SEED=$s STEPS=20000 OUT=long_f0.1_s$s python h2_md.py
  MODE=falcon REF=qiskit    MODEL=distance TRAIN_START=2 TRAIN_LOG=0 ACC_E=0.05 ACC_F=0.1 SEED=$s STEPS=20000 OUT=long_qk_f0.1_s$s python h2_md.py
  MODE=falcon REF=pennylane MODEL=distance GP_FORCES=0 TRAIN_START=2 TRAIN_LOG=0 ACC_E=0.05 ACC_F=0.1 SEED=$s STEPS=20000 OUT=long_eonly_f0.1_s$s python h2_md.py
done
for s in 1 2 3 4; do
  MODE=falcon REF=pennylane MODEL=distance TRAIN_START=2 TRAIN_LOG=0 ACC_E=0.05 ACC_F=0.5 SEED=$s STEPS=20000 OUT=long_f0.5_s$s python h2_md.py
done
python summarize_md.py

# equilibrium value of the reported temperature (exact forces, 100 ps; SI Section S1)
for s in 1 2; do
  MODE=direct REF=oracle THERMO=falcon SEED=$s STEPS=200000 OUT=eq_s$s python h2_md.py
done
python -c "from runio import load_run; import numpy as np; print('mean T after 20 ps:', np.mean([np.mean(load_run(f'eq_s{s}')['tkin'][40000:]) for s in (1, 2)]))"

# offline test of surrogate settings on exact 2.5 ps trajectories
MODE=direct REF=fci SEED=1 OUT=direct_1 python h2_md.py
MODE=direct REF=fci SEED=2 OUT=direct_2 python h2_md.py
python pseudo_al.py

# Table 3 (H3+ rows), Figure 3, Tables S11 and S12: exact FCI dynamics versus FALCON with PennyLane VQE forces, 10 seeds of 10 ps
for s in 1 2 3 4 5 6 7 8 9 10; do
  MODE=direct SEED=$s OUT=h3p_exact_s$s bash run_one.sh
  MODE=falcon REF=pennylane SEED=$s OUT=h3p_pl_f0.1_s$s bash run_one.sh
  MODE=falcon REF=pennylane ACC_F=0.05 SEED=$s OUT=h3p_pl_f0.05_s$s bash run_one.sh
done
python summarize_h3p.py exact pl_f0.1 pl_f0.05
python h3p_energy_jumps.py pl_f0.1 pl_f0.05
python plot_h3p.py
# Table 3: cost of MD driven directly by VQE forces (per step; multiply by 20000 for 10 ps)
SYSTEM=h2 REF=pennylane STEPS=400 python direct_vqe_timing.py
SYSTEM=h2 REF=qiskit STEPS=100 python direct_vqe_timing.py
SYSTEM=h3p REF=pennylane STEPS=150 python direct_vqe_timing.py
