"""Write local docker-load archives from verified OCI layers."""

import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path


class Verify:
    def __init__(self, f):
        self.f = f
        self.sha = hashlib.sha256()

    def read(self, n):
        data = self.f.read(n)
        self.sha.update(data)
        return data


for name, tag in [
    ("milvus", "milvusdb/milvus:v2.5.4"),
    ("pinecone-index", "ghcr.io/pinecone-io/pinecone-index:v1.0.0.rc0"),
    ("pinecone-local", "ghcr.io/pinecone-io/pinecone-local:v1.0.0.rc0"),
]:
    root = Path(name)
    m = json.loads((root / "manifest.json").read_text())
    config = m["config"]["digest"][7:]
    cfg = (root / config).read_bytes()
    assert hashlib.sha256(cfg).hexdigest() == config
    ids = json.loads(cfg)["rootfs"]["diff_ids"]
    dst = Path(name + ".tar")
    with tarfile.open(dst.with_suffix(".tmp"), "w") as archive:
        archive.add(root / config, arcname=config + ".json")
        assert len(ids) == len(m["layers"])
        info = {"Config": config + ".json", "RepoTags": [tag], "Layers": []}
        for dg, layer in zip(ids, m["layers"]):
            data = root / layer["digest"][7:]
            member = tarfile.TarInfo(dg[7:] + "/layer.tar")
            info["Layers"].append(member.name)
            with data.open("rb") as f:
                f.seek(-4, 2)
                member.size = int.from_bytes(f.read(4), "little")
            with gzip.open(data, "rb") as file:
                checked = Verify(file)
                archive.addfile(member, checked)
                assert "sha256:" + checked.sha.hexdigest() == dg
        data = json.dumps([info]).encode()
        member = tarfile.TarInfo("manifest.json")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    dst.with_suffix(".tmp").replace(dst)
    print(dst, dst.stat().st_size, flush=True)
