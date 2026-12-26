#!/bin/bash
set -eu
ulimit -c 0
cd "${VDB_IMAGES:-/home/tmp/vdb_local}/run/milvus"
mkdir -p state
chown nobody:nogroup state
cat > configs/embedEtcd.yaml <<'YAML'
listen-client-urls: http://127.0.0.1:2379
advertise-client-urls: http://127.0.0.1:2379
quota-backend-bytes: 4294967296
auto-compaction-mode: revision
auto-compaction-retention: '1000'
YAML
cat > configs/user.yaml <<YAML
localStorage:
  path: $PWD/state/data
rocksmq:
  path: $PWD/state/rdb_data
log:
  level: warn
common:
  storageType: local
YAML
if [[ ${1:-} == stable || ${1:-} == filter-probe ]]; then
  cat >>configs/user.yaml <<'YAML'
dataCoord:
  compaction:
    enableAutoCompaction: false
YAML
fi
if [[ -n ${VDB_MILVUS_SEAL_PROPORTION:-} ]]; then
  [[ "$1" == stable && "$VDB_MILVUS_SEAL_PROPORTION" =~ ^0\.[0-9]+$ ]]
  cat >>configs/user.yaml <<YAML
  segment:
    sealProportion: $VDB_MILVUS_SEAL_PROPORTION
YAML
fi
echo $$ > ../milvus.pid
export NO_PROXY="127.0.0.1,localhost,$(hostname -I | cut -d" " -f1)"
export no_proxy="$NO_PROXY"
if [[ ${VDB_MILVUS_FORCE_MERGE:-0} == 1 ]]; then
  export DEPLOY_MODE=STANDALONE
fi
exec /home/VectorDBBench/scripts/cpu_isolation/pin db setpriv --reuid=nobody --regid=nogroup --clear-groups env HOME="$PWD/state" LD_LIBRARY_PATH="$PWD/lib" LD_PRELOAD="$PWD/lib/libjemalloc.so" OPENBLAS_NUM_THREADS=1 GOMAXPROCS="${VDB_MILVUS_GOMAXPROCS:-18}" ETCD_USE_EMBED=true ETCD_DATA_DIR="$PWD/state/etcd" ETCD_ENDPOINTS=127.0.0.1:2379 ETCD_CONFIG_PATH="$PWD/configs/embedEtcd.yaml" COMMON_STORAGETYPE=local LOCALSTORAGE_PATH="$PWD/state/data" ROCKSMQ_PATH="$PWD/state/rdb_data" "$PWD/bin/milvus" run standalone
