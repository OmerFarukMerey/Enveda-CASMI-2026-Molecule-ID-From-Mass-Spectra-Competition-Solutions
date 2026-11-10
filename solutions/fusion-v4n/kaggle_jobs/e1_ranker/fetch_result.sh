#!/usr/bin/env bash
# Mac-side waiter for the RunPod #9 job (runpod_job.py job.sh): polls the pod, fetches result.tar when DONE, terminates the pod.
#
#   fetch_result.sh <pod_id> <ssh host:port> <dest_dir>        e.g. fetch_result.sh abc123 root@1.2.3.4:22045 data/r0/e1ranker/runpod/result
#
# Every POLL_S (300 s): is /root/e1r/DONE (or FAILED) on the pod? log the pod and the balance (runpod_job.py pod status).
#   DONE    -> rsync result.tar, result.sha256, job.log to <dest_dir>; verify the sha256; touch FETCHED on the pod; terminate the
#              pod (runpod_job.py pod terminate); confirm pods [] and currentSpendPerHr 0; exit 0.
#   FAILED  -> fetch job.log and the kernel logs to <dest_dir>/failed, touch FETCHED, terminate, exit 1.
#   MAX_H hours (default 7; MAX_S in seconds overrides it) after START_EPOCH (default: now; pass the pod's creation time) without DONE, SSH unreachable for DOWN_S
#   (30 min), or the pod gone from the account -> terminate (if still listed), exit 1.
# Overridable: MAX_H (e.g. MAX_H=5.5); for tests POLL_S MAX_S DOWN_S CONFIRM_S RETRY_S START_EPOCH SSH_KEY POD_ROOT SSH (ssh binary) RP (runpod_job.py command) PY.
set -u
[ $# -eq 3 ] || { echo "usage: $0 <pod_id> <ssh host:port> <dest_dir>" >&2; exit 64; }
POD=$1; HOSTPORT=$2; DEST=$3
HOST=${HOSTPORT%[:/]*}; PORT=${HOSTPORT##*[:/]}
[ -n "$HOST" ] && [ -n "$PORT" ] && [ "$HOST" != "$HOSTPORT" ] || { echo "bad ssh target '$HOSTPORT' (want host:port)" >&2; exit 64; }
case "$HOST" in *@*) ;; *) HOST=root@$HOST;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../../.." && pwd)
PY=${PY:-$REPO/.venv/bin/python}
RP=${RP:-"$PY $HERE/runpod_job.py"}
SSH=${SSH:-ssh}
SSH_KEY=${SSH_KEY:-$HOME/.runpod/ssh/RunPod-Key-Go}
MAX_H=${MAX_H:-7}
case "$MAX_H" in ''|*[!0-9.]*|*.*.*|.) echo "bad MAX_H '$MAX_H' (hours, e.g. 5.5)" >&2; exit 64;; esac
POLL_S=${POLL_S:-300}; MAX_S=${MAX_S:-$(awk -v h="$MAX_H" 'BEGIN { printf "%d", h * 3600 }')}; DOWN_S=${DOWN_S:-1800}; CONFIRM_S=${CONFIRM_S:-20}; RETRY_S=${RETRY_S:-30}
START_EPOCH=${START_EPOCH:-$(date +%s)}
J=${POD_ROOT:-/root/e1r}
SSH_OPTS="-i $SSH_KEY -p $PORT -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
mkdir -p "$DEST"

log() { echo "[fetch] $(date -u +%FT%TZ) $*"; }
rsh() { $SSH $SSH_OPTS "$HOST" "$@"; }

# status <pod>: one line "listed=<0|1> desired=<status> uptime=<s> pods=<n> spend=<usd/h> balance=<usd>"
status() {
  $RP pod status 2>/dev/null | "$PY" -c '
import json, sys
try:
    d = json.load(sys.stdin)
except ValueError:
    print("error"); sys.exit(0)
pods = d.get("pods") or []
mine = [p for p in pods if p.get("id") == sys.argv[1]]
p = mine[0] if mine else {}
up = (p.get("runtime") or {}).get("uptimeInSeconds")
print("listed=%d desired=%s uptime=%s pods=%d spend=%s balance=%s"
      % (bool(mine), p.get("desiredStatus"), up, len(pods), d.get("currentSpendPerHr"), d.get("clientBalance")))
' "$POD"
}

terminate_and_confirm() {
  local i st
  for i in 1 2 3 4 5 6 7 8 9 10; do
    st=$(status)
    case "$st" in *"listed=1"*) log "terminating pod $POD (try $i)"; $RP pod terminate --pod "$POD" || true;; esac
    sleep "$CONFIRM_S"
    st=$(status); log "after terminate: $st"
    case "$st" in *"pods=0 spend=0 "*|*"pods=0 spend=0.0 "*) log "confirmed: pods [], currentSpendPerHr 0"; return 0;; esac
  done
  log "NOT confirmed after 10 tries: $st (terminate the pod $POD by hand)"; return 1
}

fail() { log "FAIL: $*"; terminate_and_confirm; exit 1; }

fetch() {            # rsync the files, then verify the sha256; up to 3 tries
  local i
  for i in 1 2 3; do
    if rsync -a --partial -e "$SSH $SSH_OPTS" "$HOST:$J/result.tar" "$HOST:$J/result.sha256" "$HOST:$J/job.log" "$DEST/" &&
       (cd "$DEST" && shasum -a 256 -c result.sha256); then
      return 0
    fi
    log "fetch try $i failed"; sleep "$RETRY_S"
  done
  return 1
}

log "pod $POD at $HOST port $PORT -> $DEST; poll ${POLL_S}s, give up ${MAX_S}s after $(date -u -r "$START_EPOCH" +%FT%TZ 2>/dev/null || date -u -d "@$START_EPOCH" +%FT%TZ), SSH down limit ${DOWN_S}s"
last_ok=$(date +%s)
while true; do
  now=$(date +%s)
  st=$(status); log "status: $st"
  case "$st" in *"listed=0"*) log "pod $POD is no longer on the account (guard, EXIT trap or watchdog terminated it)"; terminate_and_confirm; exit 1;; esac
  if state=$(rsh "if [ -f $J/DONE ]; then echo DONE; elif [ -f $J/FAILED ]; then echo FAILED; else echo RUNNING; fi; tail -n 2 $J/job.log 2>/dev/null; grep -h 'structs,' $J/out/sim/log_*.txt 2>/dev/null | tail -n 1" 2>/dev/null); then
    last_ok=$now
    log "pod: $(echo "$state" | tr '\n' '|')"
    case "$(echo "$state" | head -n 1)" in
      DONE)
        log "DONE: fetching"
        fetch || fail "result.tar could not be fetched and verified"
        log "fetched and verified: $(cat "$DEST/result.sha256")"
        rsh "touch $J/FETCHED" || log "could not touch FETCHED (terminating anyway)"
        terminate_and_confirm || exit 1
        exit 0;;
      FAILED)
        mkdir -p "$DEST/failed"
        rsync -a -e "$SSH $SSH_OPTS" "$HOST:$J/*.log" "$DEST/failed/" 2>/dev/null
        rsync -a -e "$SSH $SSH_OPTS" "$HOST:$J/out/sim/log_*.txt" "$DEST/failed/" 2>/dev/null
        rsh "touch $J/FETCHED" 2>/dev/null
        fail "the job wrote FAILED ($(cat "$DEST/failed/job.log" 2>/dev/null | tail -n 1)); logs in $DEST/failed";;
    esac
  else
    log "SSH unreachable for $(( now - last_ok )) s"
    [ $(( now - last_ok )) -ge "$DOWN_S" ] && fail "SSH unreachable for ${DOWN_S}s"
  fi
  [ $(( now - START_EPOCH )) -ge "$MAX_S" ] && fail "no DONE ${MAX_S}s after start"
  sleep "$POLL_S"
done
