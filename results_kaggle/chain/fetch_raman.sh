#!/bin/bash
K=~/.local/bin/kaggle; D=/home/masud1901/research/kalman-har-robustness/results_kaggle/chain
while :; do s=$($K kernels status masud1901/kalman-har-raman-mlrod 2>&1|tail -1); case "$s" in *RUNNING*|*QUEUED*) sleep 180;; *) break;; esac; done
echo "$(date '+%F %T') raman: $s" >> $D/fetch_pending.log
mkdir -p $D/raman && for a in 1 2 3; do $K kernels output masud1901/kalman-har-raman-mlrod -p $D/raman > /dev/null 2>&1 && break; sleep 60; done
echo "$(date '+%F %T') raman downloaded -> $D/raman ($(ls $D/raman | tr '\n' ' '))" >> $D/fetch_pending.log
