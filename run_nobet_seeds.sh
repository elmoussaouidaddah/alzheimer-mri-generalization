#!/bin/bash
cd "$(dirname "$0")" || exit 1
for s in 0 1 2 3 4; do
  name=v2nb_r18
  if [ "$s" -gt 0 ]; then name=v2nb_r18_s$s; fi
  echo "=== $name (seed $s) $(date) ==="
  python3 train.py --exp "$name" --seed "$s" --proc processed_v2_nobet
done
echo "termine $(date)"
