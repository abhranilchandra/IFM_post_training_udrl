"""Keep CPU contracts independent of either incompatible Miles runtime ABI.

Opt into native tests inside the pinned image with --runtime-tests=finalized,
or use the reconstructed older Miles checkout with --runtime-tests=legacy.
"""

from pathlib import Path
import os
import sys
import tempfile


LEGACY = {
    "test_grpo_udrl.py",
    "test_mentor_udrl_weight_schedule.py",
    "test_robust_udrl.py",
    "test_udrl_only.py",
}
FINALIZED = {"test_miles_runtime_udrl.py"}
ARTIFACTS = {"test_miles_runtime_config.py", "test_miles_runtime_matrix.py"}


def pytest_configure(config):
    root = Path(__file__).resolve().parents[1]
    legacy = config.getoption("--runtime-tests") == "legacy"
    paths = [
        root / "third_party" / ("miles_legacy" if legacy else "miles_runtime_udrl_kl"),
        root / "third_party/sglang_runtime/python",
        root / "third_party" / ("Megatron-LM" if legacy else "Megatron_runtime"),
    ]
    sys.path[:0] = [str(path) for path in paths if path.is_dir()]
    # YAML validates mount sources even for CPU render tests. Give those tests
    # an existing isolated artifact root, never the live experiment volume.
    if "STORAGE_ROOT" not in os.environ:
        config._udrl_test_storage = tempfile.TemporaryDirectory(prefix="udrl-test-artifacts-")
        os.environ["STORAGE_ROOT"] = config._udrl_test_storage.name


def pytest_unconfigure(config):
    temporary = getattr(config, "_udrl_test_storage", None)
    if temporary is not None:
        os.environ.pop("STORAGE_ROOT", None)
        temporary.cleanup()


def pytest_addoption(parser):
    parser.addoption(
        "--artifact-tests",
        action="store_true",
        default=False,
        help="Include historical config/preflight tests requiring installed images and full model artifacts",
    )
    parser.addoption(
        "--runtime-tests",
        choices=("none", "finalized", "legacy"),
        default="none",
        help="Opt into contracts requiring a specific Miles runtime ABI",
    )


def pytest_ignore_collect(collection_path: Path, config):
    mode = config.getoption("--runtime-tests")
    if collection_path.name in ARTIFACTS:
        return not config.getoption("--artifact-tests")
    if collection_path.name in LEGACY:
        return mode != "legacy"
    if collection_path.name in FINALIZED:
        return mode != "finalized"
    return None
