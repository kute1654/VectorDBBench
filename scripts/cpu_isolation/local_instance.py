"""Private localhost-only CPU calibration servers, one engine per run."""

import os
import socket
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

BINARIES = {
    k: Path("/home") / p / "build/programs/clickhouse"
    for k, p in [("msdb", "MyScaleDB"), ("ms", "clickhouse"), ("ck", "ClickHouse")]
}


@contextmanager
def instance(engine, root, port, dbmask, *, tcp_port=None):
    with socket.socket() as test:
        test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        test.bind(("127.0.0.1", port))
    if tcp_port is not None:
        with socket.socket() as test:
            test.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            test.bind(("127.0.0.1", tcp_port))
    tcp_setting = f"<tcp_port>{tcp_port}</tcp_port>" if tcp_port is not None else ""
    root = root.resolve()
    root.mkdir(exist_ok=False, parents=True)
    (root / "users.xml").write_text("""<clickhouse>
    <profiles><default><max_threads>24</max_threads><max_memory_usage>16000000000</max_memory_usage></default></profiles>
    <users><default><password></password><networks><ip>127.0.0.1</ip></networks><profile>default</profile><quota>default</quota></default></users>
    <quotas><default><interval><duration>3600</duration><queries>0</queries><errors>0</errors><result_rows>0</result_rows><read_rows>0</read_rows><execution_time>0</execution_time></interval></default></quotas>
    </clickhouse>""")
    part_log = ""
    if engine == "ms" and os.getenv("MS_INSERT_DIAGNOSTICS"):
        part_log = "<part_log><database>system</database><table>part_log</table><flush_interval_milliseconds>5000</flush_interval_milliseconds></part_log>"
    (root / "config.xml").write_text(f"""<clickhouse>
    {part_log}
    <logger><level>warning</level><console>1</console></logger>
    <listen_host>127.0.0.1</listen_host><http_port>{port}</http_port>{tcp_setting}
    <path>{root}/data/</path><tmp_path>{root}/tmp/</tmp_path>
    <user_files_path>{root}/files/</user_files_path><users_config>{root}/users.xml</users_config>
    <default_profile>default</default_profile><default_database>default</default_database>
    <max_server_memory_usage>64000000000</max_server_memory_usage>
    <background_schedule_pool_size>16</background_schedule_pool_size>
    <mark_cache_size>1073741824</mark_cache_size><uncompressed_cache_size>1073741824</uncompressed_cache_size>
    </clickhouse>""")
    cmd = [
        "taskset",
        "-c",
        ",".join(map(str, sorted(dbmask))),
        str(BINARIES[engine]),
        "server",
        "--config-file",
        str(root / "config.xml"),
    ]
    with (root / "server.log").open("w") as log:
        proc = subprocess.Popen(
            cmd, cwd=root, env={**os.environ, "CLICKHOUSE_WATCHDOG_ENABLE": "0"}, stdout=log, stderr=log
        )
        try:
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError((root / "server.log").read_text()[-1600:])
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/ping", timeout=1) as r:
                        if r.read().strip() == b"Ok.":
                            break
                except OSError:
                    time.sleep(0.2)
            else:
                raise TimeoutError(str(root))
            yield proc.pid
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=90)
