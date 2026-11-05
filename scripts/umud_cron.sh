#!/bin/bash
# Reboot-proof guard for the UMUD training plan (cron: @reboot + every 10 min). Starts run_train.sh detached when the
# plan is not complete and no launcher is running. run_train.sh skips finished models, train_seg.py skips finished
# folds and resumes an interrupted fold from its per-epoch checkpoint. Process name tissues-ml-run-graph. Never submits.
U=${UMUD_ROOT:-$HOME/umud}
exec 9>"$U/.umud_cron.lock"
flock -n 9 || exit 0
grep -q "PLAN COMPLETE" "$U/log_run_train.log" 2>/dev/null && exit 0
pgrep -f "run_train.sh" >/dev/null && exit 0
cd "$U" && echo "$(date '+%F %T') cron: launcher not running -> starting run_train.sh" >> "$U/log_run_train.log"
setsid nohup bash -c 'exec -a tissues-ml-run-graph bash run_train.sh' > /dev/null 2>&1 < /dev/null &
