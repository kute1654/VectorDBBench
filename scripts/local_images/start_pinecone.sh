#!/bin/bash
set -eu
cd "${VDB_IMAGES:-/home/tmp/vdb_local}/run"
echo $$ > engine.pid
exec /home/VectorDBBench/scripts/cpu_isolation/pin db setpriv --reuid=nobody --regid=nogroup --clear-groups env PORT=5081 INDEX_TYPE=serverless DIMENSION=768 METRIC=cosine VECTOR_TYPE=dense PINECONE_HOST=127.0.0.1 ./engine
