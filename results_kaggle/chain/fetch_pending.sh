#!/bin/bash
# Wait for the combo and E3 PAMAP2 runs, then download each. Log: fetch_pending.log
K=~/.local/bin/kaggle; D=/home/masud1901/research/kalman-har-robustness/results_kaggle/chain
log(){ echo "$(date '+%F %T') $*" >> $D/fetch_pending.log; }
wait_get(){
  while :; do s=$($K kernels status masud1901/$1 2>&1|tail -1); case "$s" in *RUNNING*|*QUEUED*) sleep 180;; *) break;; esac; done
  log "$1: $s"; mkdir -p $D/$2
  for a in 1 2 3; do $K kernels output masud1901/$1 -p $D/$2 > /dev/null 2>&1 && break; sleep 60; done
  log "$1 downloaded -> $D/$2 ($(ls $D/$2 | tr '\n' ' '))"
}
log start
wait_get kalman-har-extended-e3-pamap2 e3_pamap2 &
wait_get kalman-har-combo combo &
wait; log done
