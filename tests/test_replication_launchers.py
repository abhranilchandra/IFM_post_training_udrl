import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest
import yaml

from ifm_miles.miles_runtime.config import load_config
from ifm_miles.miles_runtime.command import build_train_argv

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def capture_python(tmp_path):
    path = tmp_path / "capture_python"
    path.write_text(
        '#!/usr/bin/env python3\nimport json,os,sys\nprint(json.dumps({"argv":sys.argv[1:],"grading_mode":os.environ.get("EVAL_GRADING_MODE"),"judge_provider":os.environ.get("LLM_JUDGE_PROVIDER"),"judge_model":os.environ.get("LLM_JUDGE_MODEL")}))\n'
    )
    path.chmod(0o755)
    return path


PROFILES = sorted((ROOT / "configs/experiments").glob("*.json"))


@pytest.mark.parametrize("profile_path", PROFILES, ids=lambda path: path.stem)
def test_each_replication_profile_builds_its_standalone_command(
    profile_path, capture_python, tmp_path
):
    profile = json.loads(profile_path.read_text())
    spec = importlib.util.spec_from_file_location("profile_tool", ROOT / "tools/print_profile.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    command, env = module.command_for(profile, profile["default_action"], [])
    env["RUNTIME_PYTHON"] = str(capture_python)
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    argv = json.loads(result.stdout)["argv"]
    assert argv[:1] == ["-m"]
    assert not any("${" in item for item in argv)
    if "--set" in argv and argv[1] == "ifm_miles.miles_runtime.cli":
        overrides = {}
        for index, value in enumerate(argv):
            if value == "--set":
                key, content = argv[index + 1].split("=", 1)
                overrides[key] = yaml.safe_load(content)
        assert overrides["rollout.batch_size"] * overrides["rollout.samples_per_prompt"] == (
            overrides["training.global_batch_size"] * overrides["training.num_steps_per_rollout"]
        )
        assert overrides["rollout.temperature"] == 1.0
        assert overrides["rollout.top_p"] == 0.95
        assert overrides["training.num_epochs"] == 10
        # Exercise the real typed config and command renderer as well as bash
        # expansion. This small directory is a path fixture, never model weights;
        # resource/OOM checks with real weights are an explicit artifact suite.
        config_path = Path(argv[3])
        model = tmp_path / "model_path_fixture"
        model.mkdir()
        effective = [
            f"{key}={yaml.safe_dump(value, default_flow_style=True).strip().removesuffix('...').strip()}"
            for key, value in overrides.items()
        ]
        config = load_config(
            config_path,
            [
                *effective,
                "runtime.execution=host",
                f"runtime.python={os.sys.executable}",
                f"model.hf_checkpoint={model}",
                f"model.initial_load={model}",
                f"model.ref_load={model}",
            ],
        )
        command = build_train_argv(config)
        assert (
            int(command[command.index("--global-batch-size") + 1])
            == overrides["training.global_batch_size"]
        )


def test_all_bash_files_parse():
    for path in (ROOT / "scripts").rglob("*.sh"):
        subprocess.run(["bash", "-n", str(path)], check=True)


@pytest.mark.parametrize("profile_path", PROFILES, ids=lambda path: path.stem)
@pytest.mark.parametrize("mode", ["math_verify", "math_verify_llm_judge"])
def test_bash_grading_flags_reach_controllers_without_entering_training_arguments(
    profile_path, mode, capture_python
):
    profile = json.loads(profile_path.read_text())
    command = [
        "bash",
        str(ROOT / profile["launcher"]),
        *[
            profile["default_action"] if item == "{action}" else item
            for item in profile["arguments"]
        ],
        "--grading-mode",
        mode,
        "--judge-provider=huggingface",
        "--judge-model",
        "openai/gpt-oss-120b",
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env={**os.environ, "RUNTIME_PYTHON": str(capture_python)},
        check=True,
        capture_output=True,
        text=True,
    )
    captured = json.loads(result.stdout)
    assert captured["grading_mode"] == mode
    assert captured["judge_provider"] == "huggingface"
    assert captured["judge_model"] == "openai/gpt-oss-120b"
    assert "--grading-mode" not in captured["argv"]
    assert not any(arg.startswith("--judge-") for arg in captured["argv"])


@pytest.mark.parametrize(
    "name",
    [
        "run_dataset_eval.sh",
        "run_online_checkpoint_evals.sh",
        "run_ood_eval.sh",
        "run_llm_judge.sh",
    ],
)
@pytest.mark.parametrize("mode", ["math_verify", "math_verify_llm_judge"])
def test_eval_bash_scripts_accept_both_grading_modes(name, mode, capture_python):
    arguments = ["--input-dir", "/saved/eval"] if name == "run_llm_judge.sh" else ["plan"]
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "scripts/eval" / name),
            *arguments,
            "--grading-mode=" + mode,
            "--judge-provider",
            "huggingface",
        ],
        cwd=ROOT,
        env={**os.environ, "RUNTIME_PYTHON": str(capture_python)},
        check=True,
        capture_output=True,
        text=True,
    )
    captured = json.loads(result.stdout)
    assert captured["grading_mode"] == mode
    assert captured["judge_provider"] == "huggingface"


def test_portable_sources_do_not_contain_original_server_paths():
    for folder in ("ifm_miles", "teacher_critique_udrl", "ood_eval", "scripts", "configs"):
        for path in (ROOT / folder).rglob("*"):
            if path.suffix in {".py", ".sh", ".yaml", ".json"}:
                assert "/mnt/weka/" not in path.read_text(), path


def test_checkpoint_view_selects_explicit_weights_and_empty_optimizer_start(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "checkpoint_tool", ROOT / "tools/checkpoint_view.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = tmp_path / "original/iter_0000139"
    source.mkdir(parents=True)
    (source / ".metadata").touch()
    result = module.create_view(source, tmp_path / "view")
    reference = Path(result["REF_LOAD"])
    assert (reference / "latest_checkpointed_iteration.txt").read_text().strip() == "139"
    assert (reference / "iter_0000139").resolve() == source
    assert not list(Path(result["INITIAL_LOAD"]).iterdir())
