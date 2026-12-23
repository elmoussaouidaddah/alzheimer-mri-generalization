#!/bin/bash
# Entraine le reseau compact (memes reglages que v2) sur processed_v2_nobet, seeds 0 a 4.
# Lancer depuis la racine du depot :  nohup bash run_nobet_seeds.sh > train_nobet.log 2>&1 &
cd "$(dirname "$0")" || exit 1
for s in 0 1 2 3 4; do
  name=v2nb_r18
  if [ "$s" -gt 0 ]; then name=v2nb_r18_s$s; fi
  echo "=== $name (seed $s) $(date) ==="
  python3 train.py --exp "$name" --seed "$s" --proc processed_v2_nobet
done
echo "termine $(date)"
