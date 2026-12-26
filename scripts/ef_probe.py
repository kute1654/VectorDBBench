"""One private CK build for a short search-width diagnostic outside the main matrix."""

import os, subprocess, sys
from pathlib import Path
from serial_job import PIN, serve, DATA
import tempfile

if __name__ == "__main__":
    if len(sys.argv) > 1:
        import fair_suite as suite

        suite.GRID = [(16, 100, ef) for ef in [16, 32, 64, 128, 256, 512]]
        sys.argv = [
            "fair_suite.py",
            "run",
            "--scale",
            "100k",
            "--engine",
            "ck",
            "--experiments",
            "1",
            "--repeats",
            "1",
            "--warm",
            "1",
            "--duration",
            "4",
            "--concurrency",
            "16",
        ]
        suite.main()
    else:
        folder = Path("/home/results/VectorDBBench/serial_20261221/ef_s对照")
        folder.mkdir(exist_ok=True)
        os.environ["FAIR_SPREAD"] = "1"
        with tempfile.TemporaryDirectory(dir=DATA) as work:
            with serve("ck", Path(work), folder):
                subprocess.run([PIN, "client", sys.executable, "-u", __file__, "worker"], check=True)
