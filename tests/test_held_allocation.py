from __future__ import annotations

import pytest

from ifm_miles.miles_runtime.held_allocation import _parse_job_record, _select_hosts, _validate_job
from ifm_miles.miles_runtime.launcher import _slurm_hosts
from types import SimpleNamespace


RECORD = (
    "JobId=2137341 JobName=ifm-iq-4node-28d UserId=abhranil.chandra(1000) "
    "JobState=RUNNING Partition=main Account=iq QOS=iq RunTime=00:10:00 "
    "StartTime=2026-08-14T05:35:19 EndTime=2026-09-11T05:35:19 "
    "NodeList=fs-mbz-gpu-[507,621,909,931] NumNodes=4 NumCPUs=512 "
    "AllocTRES=cpu=512,mem=6450588M,node=4,billing=512,gres/gpu=32"
)


def test_select_disjoint_training_and_evaluation_nodes():
    hosts = [f"node-{index}" for index in range(12)]
    groups = [
        _select_hosts(hosts, nodes, offset) for nodes, offset in [(4, 0), (4, 4), (2, 8), (2, 10)]
    ]
    assert [host for group in groups for host in group] == hosts


@pytest.mark.parametrize("nodes,offset", [(0, 0), (4, -1), (4, 9), (13, 0)])
def test_select_hosts_rejects_out_of_allocation_requests(nodes, offset):
    with pytest.raises(RuntimeError, match="Cannot select"):
        _select_hosts([f"node-{index}" for index in range(12)], nodes, offset)


def test_nested_container_uses_selected_nodes_not_full_allocation(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node-[0-11]")
    monkeypatch.setenv("IFM_HELD_NODELIST", "node-4,node-5,node-6,node-7")
    monkeypatch.setattr("ifm_miles.miles_runtime.launcher.socket.gethostname", lambda: "node-4")

    def expand(argv, **kwargs):
        assert argv == ["scontrol", "show", "hostnames", "node-4,node-5,node-6,node-7"]
        return SimpleNamespace(stdout="node-4\nnode-5\nnode-6\nnode-7\n")

    monkeypatch.setattr("ifm_miles.miles_runtime.launcher.subprocess.run", expand)
    assert _slurm_hosts(4) == ["node-4", "node-5", "node-6", "node-7"]


def test_parse_held_allocation_job_record():
    parsed = _parse_job_record(RECORD)

    assert parsed["job_id"] == "2137341"
    assert parsed["user"] == "abhranil.chandra"
    assert parsed["state"] == "RUNNING"
    assert parsed["nodes"] == 4
    assert parsed["gpus"] == 32
    assert parsed["cpus"] == 512


def test_validate_held_allocation_requires_the_recorded_nodes():
    expected = {
        "job_id": "2137341",
        "user": "abhranil.chandra",
        "account": "iq",
        "qos": "iq",
        "partition": "main",
        "nodes": 4,
        "gpus_per_node": 8,
        "hosts": ["node-0", "node-1", "node-2", "node-3"],
    }
    observed = _parse_job_record(RECORD)

    _validate_job(expected, observed, ["node-3", "node-1", "node-0", "node-2"])

    with pytest.raises(RuntimeError, match="hosts"):
        _validate_job(expected, observed, ["node-0", "node-1", "node-2", "node-4"])
