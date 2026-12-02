#!/bin/bash
K=~/.local/bin/kaggle; D=/home/masud1901/research/kalman-har-robustness/results_kaggle/chain
while :; do s=$($K kernels status masud1901/kalman-har-breakdown 2>&1|tail -1); case "$s" in *RUNNING*|*QUEUED*) sleep 180;; *) break;; esac; done
echo "$(date '+%F %T') breakdown: $s" >> $D/fetch_pending.log
mkdir -p $D/breakdown && for a in 1 2 3; do $K kernels output masud1901/kalman-har-breakdown -p $D/breakdown > /dev/null 2>&1 && break; sleep 60; done
echo "$(date '+%F %T') breakdown downloaded -> $D/breakdown ($(ls $D/breakdown | tr '\n' ' '))" >> $D/fetch_pending.log
