#!/usr/bin/env bash
# Bounded native-model integration validation. No physical-quality pilot.
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"
for attempt in $(seq 1 360); do
  if [ -f weights/modelscope/provenance.json ]; then
    exec .venv/bin/python -u scripts/compare_ti2v.py \
      --image examples/northern_lights_sd.jpg \
      --prompt "A mesmerizing display of the northern lights in the Arctic." \
      --output runs/native_validation --frames 2 --check-zero
  fi
  sleep 10
done
echo 'Model checkpoint download did not complete within one hour.' >&2
exit 1
