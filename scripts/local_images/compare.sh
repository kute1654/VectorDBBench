#!/bin/bash
set -eu
cd /home/VectorDBBench
case "$1" in
  milvus) export MILVUS_URI=http://127.0.0.1:19530; unset MILVUS_TOKEN ;;
  pinecone_local) ;;
  *) exit 2 ;;
esac
if [[ "$1" == milvus && ${2:-} == filter-probe ]]; then
  exec scripts/cpu_isolation/pin client python -u scripts/local_images/filter_probe.py
fi
options=(--duration 60 --warm 10)
if [[ ${2:-} == diagnose || ${2:-} == stable ]]; then
  options=(--duration 15 --warm 5)
  case "$1" in
    milvus) options+=(--milvus-consistency Strong Session Bounded) ;;
    pinecone_local) options+=(--pinecone-local-connection close keep-alive-reconnect) ;;
  esac
elif [[ "$1" == milvus && ${2:-} == session ]]; then
  options+=(--milvus-consistency Session)
elif (( $# > 1 )); then
  exit 2
fi
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
exec scripts/cpu_isolation/pin client python -u scripts/fair_suite.py run --engine "$1" --scale 100k --experiments 1 3 --only none label_0.5p --baseline "${options[@]}" --repeats 1 --concurrency 16 --traces
