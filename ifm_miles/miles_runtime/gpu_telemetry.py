from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import socket
import subprocess
import time


STOP = False


def _stop(_signum, _frame):
    global STOP
    STOP = True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=10.0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    hostname = socket.gethostname().split(".")[0]
    path = args.output_dir / f"gpu_{hostname}_{os.getpid()}.csv"
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    fields = [
        "timestamp",
        "host",
        "index",
        "uuid",
        "utilization_gpu_percent",
        "memory_used_mib",
        "memory_total_mib",
        "power_watts",
        "temperature_c",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        while not STOP:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            timestamp = datetime.now(timezone.utc).isoformat()
            for line in result.stdout.splitlines():
                values = [part.strip() for part in line.split(",")]
                if len(values) != 7:
                    continue
                writer.writerow(dict(zip(fields, [timestamp, hostname, *values], strict=True)))
            handle.flush()
            time.sleep(max(args.interval, 1.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
