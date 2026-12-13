#!/bin/sh
set -e
# Reruns every experiment of the report, then the tables and figures.
# Reference values already in results/ are reused; delete them to recompute from scratch.
cd "$(dirname "$0")"
mkdir -p logs

for n in 500 1000; do for util in lr sgd; do for d in digits fashion synth adult; do
  python run_main.py $d $n $util > logs/main_${d}_n${n}_${util}.log
done; done; done
for d in digits fashion synth adult; do python run_main.py $d 1000 det > logs/main_${d}_n1000_det.log; done
for d in digits fashion; do python run_main.py $d 1000 noisy > logs/main_${d}_n1000_noisy.log; done

for d in digits fashion synth adult; do
  for w in 0.2 0.3333333333333333 0.6666666666666666 0.8; do python run_weighted.py $d 500 lr $w; done
  for w in 0.3333333333333333 0.6666666666666666; do python run_weighted.py $d 1000 lr $w; done
  for w in 0.3333333333333333 0.8; do python run_weighted.py $d 500 sgd $w; done
done > logs/weighted.log

python run_knn.py > logs/knn.log
python spectrum.py lr > logs/spectrum.log
python spectrum.py mlp >> logs/spectrum.log
python check_exact.py
python check_knn.py
python check_ols_weighted.py digits 500 0.8
python check_ols_weighted.py adult 500 0.3333333333333333

python tables.py
python figures.py
