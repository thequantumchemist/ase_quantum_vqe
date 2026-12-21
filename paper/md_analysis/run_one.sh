#!/bin/bash
# Run one H3+ trajectory; optionally copy its result to SAVE_DIR.
# Usage (from paper/md_analysis): MODE=... SEED=... OUT=... [REF=...] [SAVE_DIR=...] bash run_one.sh
export PYTHONPATH="$(cd ../.. && pwd)":. OMP_NUM_THREADS=1
python3 h3p_md.py 2>&1 | tail -1
if [ -n "$SAVE_DIR" ]; then cp "$OUT.npz" "$SAVE_DIR"/ && echo "saved $OUT.npz"; fi
