#!/bin/bash
# Run only the local image binaries and stop only the process started here.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export VDB_IMAGES=${VDB_IMAGES:-/home/tmp/vdb_local}
export VDB_DB_CORES=9
cd "$VDB_IMAGES"
exec 9>.local-bench.lock
flock -n 9 || exit 1
if [[ ${2:-} == stable && "$1" != milvus ]]; then exit 2; fi
case "$1" in
  milvus) launcher=start_milvus.sh; ports="19530 9091 2379" ;;
  pinecone_local) launcher=start_pinecone.sh; ports=5081 ;;
  *) echo 'Usage: bash run.sh milvus|pinecone_local' >&2; exit 2 ;;
esac
for port in $ports; do
  if (echo >"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "$port already in use" >&2
    exit 1
  fi
done
prefix=$1-$(date +%Y%m%d-%H%M%S)
bash "$here/$launcher" "${2:-}" >"$prefix.server.log" 2>&1 &
server=$!
cleanup() {
  if [[ -n ${observer:-} ]]; then
    kill -TERM "$observer" 2>/dev/null || true
    wait "$observer" || true
  fi
  kill -TERM "$server" 2>/dev/null || true
  wait "$server" || echo "Server exit code $? — check $prefix.server.log" >&2
}
trap cleanup EXIT
ready() {
  if [[ "$1" == milvus ]]; then
    curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:9091/healthz | grep -q '^OK'
  else
    curl --noproxy '*' -fs --max-time 2 -H 'Api-Key: pclocal' -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:5081/describe_index_stats | grep -Eq '"dimension" *: *768'
  fi
}
for i in {1..120}; do
  kill -0 "$server" || break
  if ready "$1"; then
    grep Cpus_allowed_list "/proc/$server/status" | tee "$prefix.cpu.log"
    grep -Eq 'Cpus_allowed_list:[[:space:]]+0-8,32-40$' "$prefix.cpu.log" || exit 1
    if [[ ${2:-} == diagnose || ${2:-} == stable ]]; then
      taskset -c 15 python "$here/observe.py" "$server" "$$" "$prefix.samples.csv" &
      observer=$!
    fi
    bash "$here/compare.sh" "$@" 2>&1 | tee "$prefix.log"
    exit 0
  fi
  sleep 1
done
echo "Check $prefix.server.log" >&2
exit 1
