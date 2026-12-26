import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

for name, tag in [
    ("milvus", "milvusdb/milvus:v2.5.4"),
    ("pinecone-index", "ghcr.io/pinecone-io/pinecone-index:latest"),
    ("pinecone-local", "ghcr.io/pinecone-io/pinecone-local:latest"),
]:
    d = Path(name)
    layout = Path("oci") / name
    blobs = layout / "blobs/sha256"
    blobs.mkdir(exist_ok=True, parents=True)
    m = json.loads((d / "manifest.json").read_text())
    digest = hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest()
    for path, target in [(d / "manifest.json", blobs / digest)] + [
        (d / x["digest"][7:], blobs / x["digest"][7:]) for x in [m["config"]] + m["layers"]
    ]:
        assert hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == target.name
        if not target.exists():
            os.link(path, target)
    (layout / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}')
    (layout / "index.json").write_text(
        json.dumps(
            dict(
                schemaVersion=2,
                manifests=[
                    dict(
                        digest="sha256:" + digest,
                        mediaType=m["mediaType"],
                        size=(d / "manifest.json").stat().st_size,
                        annotations={"org.opencontainers.image.ref.name": tag.split(":")[-1]},
                    )
                ],
            )
        )
    )
    print(tag, digest, flush=True)
    for layer in m["layers"]:
        with tarfile.open(d / layer["digest"][7:]) as t:
            for item in t:
                if item.name.startswith("milvus/") or item.name in ["engine", "control"]:
                    if not Path("run", item.name).exists():
                        t.extract(item, "run", filter="data")
for layer in json.loads(Path("milvus/manifest.json").read_text())["layers"]:
    with tarfile.open(Path("milvus") / layer["digest"][7:]) as t:
        for item in t:
            if item.isfile() and "openblas-pthread/libopenblasp-" in item.name and item.name.endswith(".so"):
                with open("run/milvus/lib/libopenblas.so.0", "wb") as f:
                    shutil.copyfileobj(t.extractfile(item), f)
                break
        else:
            continue
        break
Path("run/milvus/bin/milvus").chmod(0o755)
