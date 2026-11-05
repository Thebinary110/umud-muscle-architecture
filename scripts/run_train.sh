#!/bin/bash
# UMUD training plan, detached. Each run waits until the GPU holds no vLLM engine (the k12 pipeline's reset-prone
# stage type) and at least 40 GB host memory is available, then trains one segmentation model (5 folds + test maps).
# Logs: runs/<name>/log.txt and log_run_train.log. Process name tissues-ml-run-graph. Never submits.
set -u
cd ${UMUD_ROOT:-$HOME/umud}
PY=.venv/bin/python
wait_gpu() {
  while :; do
    eng=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -c EngineCore)
    avail=$(free -g | awk 'NR==2{print $7}')
    [ "$eng" -eq 0 ] && [ "$avail" -ge 40 ] && return 0
    echo "$(date '+%F %T') waiting: engines=$eng avail=${avail}G" >> log_run_train.log
    sleep 120
  done
}
run() {  # name kind encoder epochs [extra args]
  name=$1; kind=$2; enc=$3; ep=$4; shift 4
  [ -f "runs/$name/crops.csv" ] && { echo "$(date '+%F %T') $name already complete" >> log_run_train.log; return; }
  wait_gpu
  echo "$(date '+%F %T') START $name ($kind $enc $ep ep)" >> log_run_train.log
  $PY train_seg.py --kind $kind --encoder $enc --epochs $ep --out runs/$name "$@" >> runs_$name.stdout 2>&1
  echo "$(date '+%F %T') END $name rc=$?" >> log_run_train.log
}
mkdir -p runs
run apo_r34   apo  resnet34         40
run fasc_r34  fasc resnet34         30
run fasc_rx50 fasc resnext50_32x4d  30
run fasc_cnxs fasc tu-convnext_small 30 --bs 6 --lr 2e-4
echo "$(date '+%F %T') PLAN COMPLETE" >> log_run_train.log
