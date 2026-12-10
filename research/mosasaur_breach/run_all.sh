#!/usr/bin/env bash
# Full reproduction of every result, figure and animation (~2 h on 4 cores).
# Usage: ./run_all.sh            all v2 stages
#        ./run_all.sh verify     only one stage: verify | strategies | studies | figures | anim
#        ./run_all.sh v3         Phase III (V3) programme, ~3-4 h on 4 cores (see v3/README_V3.md)
set -euo pipefail
cd "$(dirname "$0")/src"
mkdir -p ../results/data ../results/figs ../results/anim
log() { echo "[$(date +%H:%M:%S)] $*"; }
run() { log "python3 $1"; python3 "$1" > "../results/data/${1%.py}.log" 2>&1; }

stage=${1:-all}
if [[ $stage == v3 ]]; then
  cd ../v3/src
  mkdir -p ../results/data ../results/figs ../results/anim
  for s in fit_muscle verify_v3 study_lungs study_anatomy validation3 study_physio study_froude_islands \
           study_stability uncertainty3 reopt3 uq_reopt figures3 animate3; do
    log "v3: python3 $s.py"; python3 "$s.py" > "../results/data/$s.log" 2>&1
  done
  log "done"; exit 0
fi
if [[ $stage == all || $stage == verify ]]; then
  run verify_dvm.py; run verify_body.py
fi
if [[ $stage == all || $stage == strategies ]]; then
  run strategies.py; run robust_opt.py; run explore_extra.py
fi
if [[ $stage == all || $stage == studies ]]; then
  run validation.py; run scaling.py; run density_fine.py; run phase.py; run uncertainty.py
fi
if [[ $stage == all || $stage == figures ]]; then
  log "figures"; python3 figures.py
fi
if [[ $stage == all || $stage == anim ]]; then
  log "animations"; python3 animate.py
fi
log "done"
