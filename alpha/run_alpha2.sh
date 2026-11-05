#!/bin/bash
# Second UMUD launcher on alpha: aponeurosis (folds 0+1 copied from the main box, 2-4 trained here) then the
# ResNet-34 fascicle model. Runs beside run_alpha.sh (two small jobs share the idle GPU). tissues-ml-run-graph.
cd $HOME/umud
PY=.venv/bin/python
run() { name=$1; kind=$2; enc=$3; ep=$4; shift 4
  [ -f "runs/$name/crops.csv" ] && { echo "$(date '+%F %T') $name complete" >> log_run_alpha2.log; return; }
  echo "$(date '+%F %T') START $name" >> log_run_alpha2.log
  $PY train_seg.py --kind $kind --encoder $enc --epochs $ep --out runs/$name "$@" >> runs_$name.stdout 2>&1
  echo "$(date '+%F %T') END $name rc=$?" >> log_run_alpha2.log
}
run apo_r34  apo  resnet34 40
run fasc_r34 fasc resnet34 30
echo "$(date '+%F %T') PLAN COMPLETE" >> log_run_alpha2.log
