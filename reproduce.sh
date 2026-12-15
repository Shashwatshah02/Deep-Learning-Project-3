#!/usr/bin/env bash
set -eu
export OUT="${OUT:-replication}"
for seed in 11 22 33; do
  python run.py mnist "$seed"
  python run.py fashion "$seed"
  python residual.py "$seed"
done
python analyze.py
