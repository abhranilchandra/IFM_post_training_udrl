"""Record a live Slurm allocation in the schema used by the held-node launchers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ifm_miles.math_passk import atomic_write_json
from ifm_miles.miles_runtime.held_allocation import _query_job, _expand_hosts, _validate_job


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    observed = _query_job(args.job_id)
    hosts = _expand_hosts(observed["nodelist"])
    if observed["nodes"] < 1 or observed["gpus"] % observed["nodes"]:
        raise RuntimeError("Allocation must have a uniform GPU count per node")
    record = {**observed, "hosts": hosts, "gpus_per_node": observed["gpus"] // observed["nodes"]}
    _validate_job(record, observed, hosts)
    if args.output.exists() and json.loads(args.output.read_text()) != record:
        raise FileExistsError("Existing allocation record differs; use a new --output path")
    atomic_write_json(args.output, record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
