"""Log cumulative CPU seconds for the local server and benchmark Python processes."""

import csv
import os
import sys
import time

import psutil

server = psutil.Process(int(sys.argv[1]))
parent = psutil.Process(int(sys.argv[2]))
with open(sys.argv[3], "w", buffering=1) as out:
    w = csv.writer(out)
    w.writerow(["time", "monotonic", "server", "pid", "cpu_s", "rss", "clients", "client_cpu_s", "threads", "affinity"])
    while server.is_running() and parent.is_running():
        try:
            clients = [
                c
                for c in parent.children(recursive=True)
                if c.pid != os.getpid() and c.name().startswith("python") and "resource_tracker" not in str(c.cmdline())
            ]
            w.writerow(
                [
                    time.time(),
                    time.monotonic(),
                    server.name(),
                    server.pid,
                    sum(server.cpu_times()[:2]),
                    server.memory_info().rss,
                    len(clients),
                    sum(sum(c.cpu_times()[:2]) for c in clients),
                    server.num_threads(),
                    server.cpu_affinity(),
                ]
            )
        except psutil.NoSuchProcess:
            pass
        time.sleep(1)
