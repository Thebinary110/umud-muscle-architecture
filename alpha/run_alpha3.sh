#!/bin/bash
# UMUD aponeurosis model variants on alpha (MT is the target my maps improve most on the harness). Waits until
# run_alpha.sh (fasc_cnxs) has finished so only one training runs at a time. Process name tissues-ml-run-graph.
cd $HOME/umud
PY=.venv/bin/python
until grep -q "PLAN COMPLETE" log_run_alpha.log 2>/dev/null; do sleep 120; done
run() { name=$1; kind=$2; enc=$3; ep=$4; shift 4
  [ -f "runs/$name/crops.csv" ] && { echo "$(date '+%F %T') $name complete" >> log_run_alpha3.log; return; }
  echo "$(date '+%F %T') START $name" >> log_run_alpha3.log
  $PY train_seg.py --kind $kind --encoder $enc --epochs $ep --out runs/$name "$@" >> runs_$name.stdout 2>&1
  echo "$(date '+%F %T') END $name rc=$?" >> log_run_alpha3.log
}
run apo_rx50 apo resnext50_32x4d  40
run apo_cnxs apo tu-convnext_small 40 --bs 6 --lr 2e-4
echo "$(date '+%F %T') PLAN COMPLETE" >> log_run_alpha3.log
