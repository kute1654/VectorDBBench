"""Run a 16-query-worker CPU sensitivity test from /home/VectorDBBench."""
import argparse
import os
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path


def sample(mask):
    values = {}
    for line in Path('/proc/stat').read_text().splitlines():
        key, *v = line.split()
        if key in mask:
            fields = list(map(int, v[:8]))
            values[key] = (sum(fields), fields[3] + fields[4])
    if set(values) != mask:
        raise RuntimeError('missing per-CPU counters')
    return time.monotonic(), values


def utilization(history, start, end):
    rows = [v for t, v in history if start <= t <= end]
    if len(rows) < 2:
        raise RuntimeError('insufficient CPU samples')
    busy = []
    for key, (total, idle) in rows[-1].items():
        t0, i0 = rows[0][key]
        busy.append(100 * (1 - (idle-i0)/(total-t0)))
    return statistics.mean(busy), max(busy)


def test(a, cores):
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fair_summary import trace_name
    pin = str(Path(__file__).resolve().with_name("pin"))
    env = dict(os.environ, VDB_DB_CORES="12")
    client = json.loads(subprocess.check_output([pin, "layout"], env=env))["client"]
    ids = client[4-cores:4] + client[-cores:]
    mask = {f'cpu{i}' for i in ids}
    cmd = [str(Path(__file__).resolve().with_name('pin')), 'client', 'taskset',
           '-c', ','.join(map(str, ids)), sys.executable, '-u', 'scripts/fair_suite.py',
           'run', '--tier', 'controlled', '--profile', a.profile, '--scale', a.scale,
           '--engine', a.engine, '--concurrency', '16', '--baseline', '--experiments',
           str(a.exp), '--traces', '--duration', '60', '--warm', '10', '--repeats', '3']
    print('client physical cores', cores, flush=True)
    with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, text=True) as proc:
        folder = None
        for line in proc.stdout:
            print(line, end='', flush=True)
            if len(line) < 512 and (Path(line.strip())/'args.json').is_file():
                folder = Path(line.strip())
                break
        history = []
        while proc.poll() is None:
            history.append(sample(mask))
            try:
                output, _ = proc.communicate(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
            print(output, end='')
        if proc.returncode or not folder or not (folder/'complete').is_file():
            raise RuntimeError('run failed or incomplete')
    result = []
    for line in (folder/'points.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['env']['client_cpus'] != ids:
            raise RuntimeError('unexpected client CPU affinity')
        trace = np.load(folder / trace_name(row),
                        mmap_mode='r')
        start = trace[:, 0].min()
        avg, peak = utilization(history, start, start + row['duration'])
        point = dict(cores=cores, rep=row['rep'], qps=row['qps'], p99_ms=row['p99_ms'],
                     cpu_avg_pct=avg, busiest_cpu_pct=peak,
                     avg_outstanding=row['qps']*row['avg_ms']/1000,
                     rate_ok=row['rate_ok'], actual_rate=row['actual_rate'])
        result.append(point)
    if len(result) != 3:
        raise RuntimeError('expected three runs')
    (folder/'capacity.json').write_text(json.dumps(result, indent=2))
    print(folder/'capacity.json', result)
    return {k: statistics.median(r[k] for r in result)
            for k in ('qps','p99_ms','cpu_avg_pct','busiest_cpu_pct','avg_outstanding')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--engine', default='msdb')
    parser.add_argument('--scale', default='100k', choices=['100k','1m','10m'])
    parser.add_argument('--exp', type=int, choices=[1,4], default=1)
    parser.add_argument('--reverse', action='store_true')
    args = parser.parse_args()
    medians = {n: test(args, n) for n in ([4,2] if args.reverse else [2,4])}
    print('medians', json.dumps(medians, indent=2))
