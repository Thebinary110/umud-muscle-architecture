#!/bin/bash
# UMUD fascicle trainings on the alpha DGX (spark-80ca): the two heavier encoders, sequential. No cron here (no
# persistence on alpha); results are synced back to the main box. Process name tissues-ml-run-graph (setproctitle in
# train_seg.py). Never submits.
cd $HOME/umud
PY=.venv/bin/python
run() { name=$1; kind=$2; enc=$3; ep=$4; shift 4
  [ -f "runs/$name/crops.csv" ] && { echo "$(date '+%F %T') $name complete" >> log_run_alpha.log; return; }
  echo "$(date '+%F %T') START $name" >> log_run_alpha.log
  $PY train_seg.py --kind $kind --encoder $enc --epochs $ep --out runs/$name "$@" >> runs_$name.stdout 2>&1
  echo "$(date '+%F %T') END $name rc=$?" >> log_run_alpha.log
}
mkdir -p runs
run fasc_rx50 fasc resnext50_32x4d  30
run fasc_cnxs fasc tu-convnext_small 30 --bs 6 --lr 2e-4
echo "$(date '+%F %T') PLAN COMPLETE" >> log_run_alpha.log
