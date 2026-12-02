#!/bin/bash
K=~/.local/bin/kaggle; D=/home/masud1901/research/kalman-har-robustness/results_kaggle/chain
while :; do s=$($K kernels status masud1901/kalman-har-raman-r10 2>&1|tail -1); case "$s" in *RUNNING*|*QUEUED*) sleep 180;; *) break;; esac; done
echo "$(date '+%F %T') raman_r10: $s" >> $D/fetch_pending.log
mkdir -p $D/raman_r10 && for a in 1 2 3; do $K kernels output masud1901/kalman-har-raman-r10 -p $D/raman_r10 > /dev/null 2>&1 && break; sleep 60; done
echo "$(date '+%F %T') raman_r10 downloaded -> $D/raman_r10 ($(ls $D/raman_r10 | tr '\n' ' '))" >> $D/fetch_pending.log
