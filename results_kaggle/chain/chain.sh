#!/bin/bash
# Run the Kaggle phases one after another: E1 (already pushed) -> E2 -> PAMAP2. Downloads each output.
K=~/.local/bin/kaggle
REPO=/home/masud1901/research/kalman-har-robustness
OUT=$REPO/results_kaggle/chain
log(){ echo "$(date '+%F %T') $*" >> $OUT/chain.log; }
wait_done(){  # $1 kernel slug; echoes final status
  while :; do
    s=$($K kernels status masud1901/$1 2>&1 | tail -1)
    case "$s" in *RUNNING*|*QUEUED*) sleep 300;; *"Authentication"*|*"rror:"*) log "status check problem: $s"; sleep 300;; *) echo "$s"; return;; esac
  done
}
fetch(){  # $1 slug, $2 dir
  mkdir -p $OUT/$2
  for a in 1 2 3; do $K kernels output masud1901/$1 -p $OUT/$2 >> $OUT/chain.log 2>&1 && break; sleep 120; done
  log "downloaded $1 -> $OUT/$2: $(ls $OUT/$2 | tr '\n' ' ')"
}
run(){  # $1 slug, $2 notebook dir (empty = already pushed), $3 out dir
  if [ -n "$2" ] && should_push $1; then log "pushing $2"; $K kernels push -p $REPO/$2 >> $OUT/chain.log 2>&1; 
    for i in $(seq 1 40); do case "$($K kernels status masud1901/$1 2>&1|tail -1)" in *RUNNING*|*QUEUED*) break;; esac; sleep 30; done; fi
  s=$(wait_done $1); log "$1 finished: $s"; fetch $1 $3
}
should_push(){  # skip if the cloud scheduled task already started this kernel
  st=$($K kernels status masud1901/$1 2>&1 | tail -1)
  case "$st" in *RUNNING*|*QUEUED*) log "$1 already running, not pushing"; return 1;; esac
  last=$($K kernels list --mine --page-size 100 2>/dev/null | awk -v k="masud1901/$1" '$1==k{for(i=1;i<=NF;i++) if($i ~ /^20[0-9][0-9]-/){print $i; exit}}')
  if [ -n "$last" ] && [[ "$last" > "2026-11-27" ]] && [ "$1" != kalman-har-extended-e1-uci ]; then log "$1 already relaunched ($last), not pushing"; return 1; fi
  return 0
}
log "chain start"
run kalman-har-extended-e2-ms-wisdm "" e2_ms_wisdm
run kalman-har-rts-fix kaggle/rts_fix rts_fix
run kalman-har-pamap2-phase-c kaggle/pamap2 pamap2
log "chain done"
