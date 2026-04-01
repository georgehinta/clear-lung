#!/usr/bin/env bash
set -euo pipefail

python run.py --config configs/baseline.yaml
python run.py --config configs/noise_gaussian.yaml
python run.py --config configs/noise_poisson.yaml
