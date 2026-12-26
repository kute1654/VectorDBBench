#!/bin/bash
# Fetch the immutable Linux/amd64 manifests and create local archives.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export VDB_IMAGES=${VDB_IMAGES:-/home/tmp/vdb_local}
mkdir -p "$VDB_IMAGES"
cd "$VDB_IMAGES"
exec 9>.local-bench.lock
flock -n 9 || exit 1
if [[ -e run ]]; then
    echo "Use a fresh VDB_IMAGES directory to protect existing runtime files." >&2
    exit 1
fi
unset PYTHONOPTIMIZE
python "$here/pull.py" milvusdb/milvus sha256:081e5471cb53756bd86bf2e2bfbedadec9e87cb181583c6f19410b23a711be00
python "$here/pull.py" pinecone-io/pinecone-local sha256:0f944585830a30c37260ac6534c7c206280490947e1ddbb716474166b517b6c7
python "$here/pull.py" pinecone-io/pinecone-index sha256:d60708292452e1e1d0740da86f653706a73b3682f302e1f0c18908f59e7ec7e0
python "$here/export.py"
python "$here/pack.py"
sha256sum milvus.tar pinecone-index.tar pinecone-local.tar > SHA256SUMS
