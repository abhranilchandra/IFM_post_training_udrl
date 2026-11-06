import json
from pathlib import Path
from types import SimpleNamespace

from ifm_miles.miles_runtime.config import dump_config, load_config
from ifm_miles.miles_runtime.preflight import validate_miles_argument_matrix
from scripts.miles_runtime.validate_native_matrix import (
    BASE_OVERRIDES,
    CASES,
    build_case_configs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
UDRL_CONFIG = PROJECT_ROOT / "configs/miles_runtime/qwen3_1p7b_grpo_udrl_sync_1node_smoke.yaml"


def test_native_matrix_cases_are_self_contained_over_udrl_profile(tmp_path):
    for name, case_overrides in CASES.items():
        config = load_config(
            UDRL_CONFIG,
            [
                f"run.root={tmp_path / name}",
                f"run.name=native_matrix_{name}",
                *BASE_OVERRIDES,
                *case_overrides,
            ],
        )
        expected_objective = "grpo_udrl" if name.startswith("grpo_udrl") else None
        if name == "udrl_wrong_sync":
            expected_objective = "udrl_wrong"
        elif name == "udrl_correct_wrong_sync":
            expected_objective = "udrl_correct_wrong"
        elif name == "udrl_correct_sync":
            expected_objective = "udrl_correct"
        assert config["objective"]["kind"] == (expected_objective or "grpo")


def test_native_matrix_imports_miles_once_for_all_cases(monkeypatch, tmp_path):
    configs = {
        name: load_config(
            UDRL_CONFIG,
            [
                f"run.root={tmp_path / name}",
                f"run.name={name}",
                *BASE_OVERRIDES,
                *case_overrides,
            ],
        )
        for name, case_overrides in list(CASES.items())[:2]
    }
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        cases = json.loads(argv[-1])
        report = {name: {"loss_type": "policy_loss"} for name in cases}
        return SimpleNamespace(
            returncode=0,
            stdout="IFM_MILES_MATRIX=" + json.dumps(report) + "\n",
            stderr="",
        )

    monkeypatch.setattr(
        "ifm_miles.miles_runtime.preflight.subprocess",
        SimpleNamespace(run=fake_run),
    )

    reports = validate_miles_argument_matrix(configs, tmp_path / "matrix.log")

    assert set(reports) == set(configs)
    assert len(calls) == 1
    assert Path(tmp_path / "matrix.log").is_file()


def test_native_matrix_never_mutates_its_frozen_parent_config(tmp_path):
    parent_root = tmp_path / "parent"
    parent = load_config(
        UDRL_CONFIG,
        [
            f"run.root={parent_root}",
            f"resolved_config_path={parent_root / 'frozen.yaml'}",
        ],
    )
    parent_path = Path(parent["resolved_config_path"])
    dump_config(parent, parent_path)
    before = parent_path.read_bytes()

    cases = build_case_configs(parent_path, tmp_path / "matrix")

    assert parent_path.read_bytes() == before
    for name, config in cases.items():
        case_root = (tmp_path / "matrix" / name).resolve()
        assert Path(config["resolved_config_path"]).resolve().is_relative_to(case_root)
        assert Path(config["checkpoint"]["directory"]).resolve().is_relative_to(case_root)
        assert Path(config["resolved_config_path"]).is_file()
