"""One private service per sequential experiment block."""

import contextlib, os, json, subprocess, sys, shutil, tempfile, time, socket, urllib.request
from pathlib import Path
from cpu_isolation.local_instance import instance, BINARIES

HERE = Path(__file__).resolve().parent
PIN = HERE / "cpu_isolation/pin"
DATA = Path("/home/tmp/vdb_local")
MERGE_MILVUS = DATA / "milvus-force-merge"
DATASET_ROOT = Path("/home/datasets/vectordb_bench")
RESULTS_ROOT = Path("/home/results/VectorDBBench")
PORTS = dict(ck=8123, ms=8223)
TCP_PORTS = dict(ck=19000, ms=19100)
LAYOUT = json.loads(subprocess.check_output([PIN, "layout"]))
DB = LAYOUT["db"]


def cmd(*args, **kw):
    return subprocess.check_output(args, text=True, **kw).strip()


@contextlib.contextmanager
def serve(engine, tmp, logs, *, native=False):
    if engine in PORTS:
        with instance(
            engine, tmp / "server", PORTS[engine], DB, tcp_port=TCP_PORTS[engine] if native else None
        ) as pid:
            try:
                yield pid, cmd(BINARIES[engine], "client", "--version")
            finally:
                shutil.copyfile(tmp / "server/server.log", logs / "server.log")
        return
    with external(engine, tmp, logs) as pair:
        yield pair


def run(block, engine, scale, exp, opts):
    fixed = "--fixed-hnsw" in opts
    smoke = "--quick-smoke" in opts
    os.environ.update(
        DATASET_LOCAL_DIR=str(DATASET_ROOT),
        RESULTS_LOCAL_DIR=str(RESULTS_ROOT),
        FAIR_SPREAD="1",
        NO_PROXY="localhost,127.0.0.1",
        no_proxy="localhost,127.0.0.1",
    )
    if exp != 2:
        from fair_data import files

        missing = [path for path in files(scale) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing benchmark dataset files: {missing}")
    shared = os.getenv("VDB_CPU_MODE") == "shared"
    expected = list(range(16)) + list(range(32, 48)) if shared else list(range(9)) + list(range(32, 41))
    if DB != expected:
        raise RuntimeError(LAYOUT)
    if shutil.disk_usage(DATA).free < 20 * 2**30:
        raise RuntimeError("Less than 20 GiB free before launch")
    block.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA, prefix="serial_") as work:
        tmp = Path(work)
        tmp.chmod(0o755)
        if fixed and engine in TCP_PORTS:
            os.environ["FAIR_NATIVE_PORT"] = str(TCP_PORTS[engine])
        if fixed and engine == "qdrant":
            os.environ["QDRANT_GRPC_PORT"] = "16334"
        if fixed and engine == "milvus":
            os.environ["VDB_MILVUS_SEAL_PROPORTION"] = "0.80"
            os.environ["VDB_MILVUS_GOMAXPROCS"] = str(len(DB))
            os.environ["VDB_MILVUS_FORCE_MERGE"] = "1"
        with serve(engine, tmp, block, native=fixed) as (pid, version):
            profile = block / "profile.json"
            spec = dict(
                server_pids=[pid],
                server_cpus=DB,
                client_cpus=LAYOUT["client"],
                version=version,
                storage="local-nvme",
                exclusive=False,
                local=True,
                ram_gib=None,
                cpu_mode="shared" if shared else "split",
            )
            profile.write_text(json.dumps(spec))
            args = [
                PIN,
                "client",
                MERGE_MILVUS / "venv/bin/python" if fixed and engine == "milvus" else sys.executable,
                "-u",
                HERE / "fair_suite.py",
                "run",
                "--tier",
                "pinned",
                "--profile",
                profile,
                "--engine",
                engine,
                "--scale",
                scale,
                "--experiments",
                str(exp),
                "--duration",
                ("5" if exp in (3, 4) else "2") if smoke else "30" if fixed else "60",
                "--warm",
                "1" if smoke else "10",
                "--concurrency",
                "16",
                "--repeats",
                "1" if smoke else "3",
                *opts,
            ]
            if engine == "milvus" and exp in (1, 3):
                args += ["--milvus-consistency", "Bounded" if fixed else "Session"]
            if engine == "milvus" and exp in (4, 5):
                args += ["--milvus-consistency", "Strong"]
            with (block / "client.log").open("w") as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
            folder = next(
                Path(line)
                for line in (block / "client.log").read_text().splitlines()
                if line.startswith(str(RESULTS_ROOT / "fair_runs") + "/")
            )
            if not (folder / "complete").is_file():
                raise RuntimeError("missing completion marker")
            (block / "result").write_text(str(folder))


@contextlib.contextmanager
def external(engine, tmp, logs):
    import signal, secrets

    environment = os.environ.copy()
    work = tmp / "service"
    work.mkdir()
    with (logs / "server.log").open("w") as stream:
        if engine == "milvus":
            ports = [19530, 9091, 2379, 2380]
            m = work / "run/milvus"
            m.mkdir(parents=True)
            force_merge = os.getenv("VDB_MILVUS_FORCE_MERGE") == "1"
            runtime = (MERGE_MILVUS if force_merge else DATA) / "run/milvus"
            for d in ["lib", "bin"]:
                (m / d).symlink_to(runtime / d)
            shutil.copytree(runtime / "configs", m / "configs")
            environment["VDB_IMAGES"] = str(work)
            os.environ["MILVUS_URI"] = "http://127.0.0.1:19530"
            os.environ.pop("MILVUS_TOKEN", None)
            command = ["bash", HERE / "local_images/start_milvus.sh", "stable"]
            health = "http://127.0.0.1:9091/healthz"
        elif engine == "qdrant":
            ports = [16333, 16334]
            q = DATA / "run/qdrant"
            shutil.copytree(q / "config", work / "config")
            shutil.chown(work, user="nobody", group="nogroup")
            environment.update(
                QDRANT__SERVICE__HOST="127.0.0.1",
                QDRANT__SERVICE__HTTP_PORT="16333",
                QDRANT__SERVICE__GRPC_PORT="16334",
                QDRANT__SERVICE__MAX_REQUEST_SIZE_MB="256",
                QDRANT__TELEMETRY_DISABLED="true",
                HOME=str(work),
            )
            os.environ["QDRANT_URL"] = "http://127.0.0.1:16333"
            os.environ.pop("QDRANT_API_KEY", None)
            command = [PIN, "db", "setpriv", "--reuid=nobody", "--regid=nogroup", "--clear-groups", q / "qdrant"]
            health = os.environ["QDRANT_URL"] + "/"
        elif engine == "pgvector":
            import psycopg

            ports = [15432]
            pg = Path("/usr/local/pgsql/bin")
            shutil.chown(work, user="postgres", group="postgres")
            work.chmod(0o700)
            base = [PIN, "db", "setpriv", "--reuid=postgres", "--regid=postgres", "--clear-groups"]
            shared_buffers_mib = (
                int(os.environ["VDB_PG_SHARED_BUFFERS_MIB"])
                if "VDB_PG_SHARED_BUFFERS_MIB" in os.environ
                else 1024 * int(os.getenv("VDB_PG_SHARED_BUFFERS_GIB", "2"))
            )
            if shared_buffers_mib < 1:
                raise ValueError("shared_buffers must be positive")
            secret = secrets.token_hex(24)
            with tempfile.NamedTemporaryFile(mode="w", dir=work, prefix="pg-password-") as password_file:
                password_file.write(secret + "\n")
                password_file.flush()
                shutil.chown(password_file.name, user="postgres", group="postgres")
                subprocess.run(
                    [
                        *base,
                        pg / "initdb",
                        "-D",
                        work / "pg",
                        "--encoding=UTF8",
                        "--locale=C",
                        "--auth-host=scram-sha-256",
                        "--auth-local=peer",
                        "--pwfile",
                        password_file.name,
                    ],
                    cwd=work,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=stream,
                    check=True,
                )
            command = [
                *base,
                pg / "postgres",
                "-D",
                work / "pg",
                "-k",
                work,
                "-h",
                "127.0.0.1",
                "-p",
                "15432",
                "-c",
                f"shared_buffers={shared_buffers_mib}MB",
                "-c",
                "maintenance_work_mem=12GB",
                "-c",
                "max_parallel_maintenance_workers=7",
                "-c",
                "max_wal_size=3GB",
            ]
            os.environ["PGVECTOR_DSN"] = f"host=127.0.0.1 port=15432 dbname=postgres user=postgres password={secret}"
        else:
            raise ValueError(engine)
        for port in ports:
            with socket.socket() as test:
                test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                test.bind(("127.0.0.1", port))
        proc = subprocess.Popen(command, cwd=work, env=environment, stdout=stream, stderr=stream)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("server exited before ready")
                if engine == "pgvector":
                    try:
                        cn = psycopg.connect(os.environ["PGVECTOR_DSN"], connect_timeout=2, autocommit=True)
                    except psycopg.OperationalError:
                        time.sleep(0.5)
                        continue
                    with cn:
                        cn.execute("CREATE EXTENSION vector")
                        effective = cn.execute("SELECT pg_size_bytes(current_setting('shared_buffers'))").fetchone()[0]
                        if effective != shared_buffers_mib * 2**20:
                            raise RuntimeError(f"Unexpected shared_buffers: {effective} bytes")
                        (logs / "pg_shared_buffers.txt").write_text(f"{effective} bytes\n")
                        version = cn.execute(
                            "select version() || ' pgvector ' || extversion from pg_extension where extname='vector'"
                        ).fetchone()[0]
                    break
                try:
                    with urllib.request.urlopen(health, timeout=2) as res:
                        body = res.read()
                    if engine == "qdrant":
                        version = "Qdrant " + json.loads(body)["version"]
                        break
                    if body.strip() == b"OK":
                        if force_merge:
                            version = cmd(
                                MERGE_MILVUS / "venv/bin/python", "-c",
                                "from pymilvus import MilvusClient; "
                                "print(MilvusClient('http://127.0.0.1:19530').get_server_version(timeout=20))",
                            )
                            if "2.6.18" not in version:
                                raise RuntimeError(f"Unexpected Force Merge Milvus version: {version}")
                            version = f"Milvus {version} standalone"
                        else:
                            version = "Milvus 2.5.4 standalone"
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(engine)
            expected = json.loads(subprocess.check_output([PIN, "layout"]))["db"]
            if sorted(os.sched_getaffinity(proc.pid)) != expected:
                raise ValueError("server mask")
            yield proc.pid, version
            if proc.poll() is not None:
                raise RuntimeError("premature server exit")
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT if engine == "pgvector" else signal.SIGTERM)
                try:
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            (logs / "shutdown.txt").write_text(str(proc.returncode))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:])
