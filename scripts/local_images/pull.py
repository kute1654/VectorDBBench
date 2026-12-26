import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def download(url, headers=None):
    for i in range(4):
        try:
            r = requests.get(url, headers=headers, stream=True, timeout=60)
            if r.status_code == 200:
                return r
            print(url.split("?")[0], r.status_code, r.text[:130], flush=True)
            if r.status_code < 500:
                break
        except requests.RequestException as e:
            print(type(e), flush=True)
        time.sleep(2**i)
    raise RuntimeError(url.split("?")[0])


def pull(name, tag):
    is_gh = name.startswith("pinecone")
    reg = "ghcr.io" if is_gh else "registry-1.docker.io"
    auth = "ghcr.io/token?service=ghcr.io" if is_gh else "auth.docker.io/token?service=registry.docker.io"
    target = Path(name.split("/")[-1])
    target.mkdir(exist_ok=True)
    token = download(f"https://{auth}&scope=repository:{name}:pull").json()["token"]
    headers = {
        "Authorization": "Bearer " + token,
        "Accept": "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.index.v1+json",
    }
    base = f"https://{reg}/v2/{name}/"

    def manifest(ref):
        data = download(base + "manifests/" + ref, headers).content
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        if ref.startswith("sha256:"):
            assert digest == ref
        print(name, digest, flush=True)
        m = json.loads(data)
        if "manifests" in m:
            (target / "index.json").write_bytes(data)
            return manifest(
                next(
                    x["digest"]
                    for x in m["manifests"]
                    if x["platform"]["architecture"] == "amd64" and x["platform"]["os"] == "linux"
                )
            )
        (target / "manifest.json").write_bytes(data)
        return m

    m = manifest(tag)
    print(name, sum(x["size"] for x in m["layers"]) / 1e6, "MB", flush=True)

    def blob(obj):
        dg = obj["digest"]
        path = target / dg[7:]
        if path.exists() and hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == dg[7:]:
            return
        for n in range(3):
            try:
                with download(base + "blobs/" + dg, headers) as r, path.with_suffix(".partial").open("wb") as f:
                    for part in r.iter_content(2**20):
                        f.write(part)
                assert path.with_suffix(".partial").stat().st_size == obj["size"]
                assert hashlib.file_digest(path.with_suffix(".partial").open("rb"), "sha256").hexdigest() == dg[7:]
                path.with_suffix(".partial").rename(path)
                print(name, dg[:16], obj["size"], flush=True)
                return
            except (requests.RequestException, AssertionError) as e:
                print(type(e), flush=True)
        raise RuntimeError(dg)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(blob, [m["config"]] + m["layers"]))
    print(name, "verified", flush=True)


if __name__ == "__main__":
    pull(*sys.argv[1:])
