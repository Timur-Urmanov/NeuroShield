#!/bin/bash
# runs the remaining studies sequentially after the strategy study finishes
cd /home/user/NeuroShield/research/mosasaur_breach/src
while kill -0 1337 2>/dev/null; do sleep 10; done
python3 validation.py > ../results/data/validation.log 2>&1
python3 scaling.py > ../results/data/scaling.log 2>&1
python3 phase.py > ../results/data/phase.log 2>&1
python3 uncertainty.py > ../results/data/uncertainty.log 2>&1
echo ALLDONE >> ../results/data/uncertainty.log
