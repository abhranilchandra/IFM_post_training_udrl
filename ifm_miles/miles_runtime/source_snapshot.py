from __future__ import annotations

import hashlib
import copy
import json
import os
from pathlib import Path
import shutil
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT_FORMAT_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_source_path(path: Path) -> Path:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        prefix = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:12]
        return Path("external") / f"{prefix}-{path.name}"


def _source_files(config: dict[str, Any]) -> list[tuple[Path, Path]]:
    paths = list((PROJECT_ROOT / "ifm_miles").rglob("*.py"))
    paths.extend(
        path
        for path in (PROJECT_ROOT / "scripts/miles_runtime").rglob("*")
        if path.is_file() and path.suffix in {".py", ".sh"}
    )
    paths.append(PROJECT_ROOT / "scripts/watch_checkpoint_retention.py")
    paths.append(Path(config["model"]["model_args_file"]))
    overlay_root = Path(config["runtime"]["python_overlay"])
    paths.extend(
        path
        for path in overlay_root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    )

    by_relative_path: dict[Path, Path] = {}
    for path in paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Runtime source file is missing: {resolved}")
        by_relative_path[_relative_source_path(resolved)] = resolved
    return sorted(by_relative_path.items(), key=lambda item: item[0].as_posix())


def _snapshot_digest(sources: list[tuple[Path, Path]]) -> str:
    digest = hashlib.sha256()
    for relative, source in sources:
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        with source.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def validate_source_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    runtime = config["runtime"]
    destination = Path(runtime["source_snapshot"])
    expected = str(runtime["source_snapshot_sha256"])
    manifest_path = destination / "source_snapshot_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Source snapshot is incomplete: {destination}") from exc
    if manifest.get("format_version") != SNAPSHOT_FORMAT_VERSION:
        raise RuntimeError(f"Unsupported source snapshot format under {destination}")
    if manifest.get("sha256") != expected:
        raise RuntimeError(
            f"Source snapshot manifest reports {manifest.get('sha256')}, expected {expected}"
        )

    sources = []
    for record in manifest.get("files", []):
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Unsafe source snapshot path: {relative}")
        path = destination / relative
        actual = sha256_file(path)
        if actual != record.get("sha256"):
            raise RuntimeError(
                f"Source snapshot file changed: {path} has {actual}, expected {record.get('sha256')}"
            )
        sources.append((relative, path))
    actual_digest = _snapshot_digest(sources)
    if actual_digest != expected:
        raise RuntimeError(f"Source snapshot tree changed: {actual_digest}, expected {expected}")
    return manifest


def create_source_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    runtime = config["runtime"]
    if runtime.get("source_snapshot") and runtime.get("source_snapshot_sha256"):
        return validate_source_snapshot(config)

    sources = _source_files(config)
    digest = _snapshot_digest(sources)
    snapshots_root = Path(config["run"]["root"]) / "source_snapshots"
    destination = snapshots_root / digest
    manifest_path = destination / "source_snapshot_manifest.json"

    if not destination.exists():
        snapshots_root.mkdir(parents=True, exist_ok=True)
        temporary = snapshots_root / f".{digest}.tmp-{os.getpid()}"
        if temporary.exists():
            shutil.rmtree(temporary)
        try:
            files = []
            for relative, source in sources:
                target = temporary / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                files.append(
                    {
                        "path": relative.as_posix(),
                        "source": str(source),
                        "sha256": sha256_file(target),
                        "bytes": target.stat().st_size,
                    }
                )
            temporary.mkdir(parents=True, exist_ok=True)
            (temporary / "source_snapshot_manifest.json").write_text(
                json.dumps(
                    {
                        "format_version": SNAPSHOT_FORMAT_VERSION,
                        "sha256": digest,
                        "files": files,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            try:
                temporary.replace(destination)
            except FileExistsError:
                shutil.rmtree(temporary)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    original_model_args = Path(config["model"]["model_args_file"]).resolve()
    model_args_relative = _relative_source_path(original_model_args)
    config["runtime"]["source_snapshot"] = str(destination)
    config["runtime"]["source_snapshot_sha256"] = digest
    overlay_relative = _relative_source_path(Path(config["runtime"]["python_overlay"]).resolve())
    config["runtime"]["python_overlay"] = str(destination / overlay_relative)
    if config["runtime"]["execution"] == "container":
        config["runtime"]["container_workdir"] = str(destination)
    config["model"]["model_args_file"] = str(destination / model_args_relative)
    return validate_source_snapshot(config)


def freeze_resolved_config(config: dict[str, Any]) -> dict[str, Any]:
    semantic_config = copy.deepcopy(config)
    semantic_config["resolved_config_path"] = None
    semantic_bytes = yaml.safe_dump(semantic_config, sort_keys=True).encode("utf-8")
    semantic_digest = hashlib.sha256(semantic_bytes).hexdigest()
    destination = (
        Path(config["run"]["root"]) / "config_snapshots" / semantic_digest / "resolved_config.yaml"
    )
    config["resolved_config_path"] = str(destination)
    serialized = yaml.safe_dump(config, sort_keys=False).encode("utf-8")
    content_digest = hashlib.sha256(serialized).hexdigest()

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != serialized:
            raise RuntimeError(f"Resolved config snapshot changed: {destination}")
    else:
        temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        temporary.write_bytes(serialized)
        try:
            temporary.replace(destination)
        except FileExistsError:
            temporary.unlink(missing_ok=True)
            if destination.read_bytes() != serialized:
                raise RuntimeError(f"Resolved config snapshot changed: {destination}")

    sidecar = destination.with_suffix(destination.suffix + ".sha256")
    sidecar_content = f"{content_digest}  {destination.name}\n"
    if sidecar.exists() and sidecar.read_text(encoding="utf-8") != sidecar_content:
        raise RuntimeError(f"Resolved config checksum sidecar changed: {sidecar}")
    sidecar.write_text(sidecar_content, encoding="utf-8")
    return {
        "path": str(destination),
        "semantic_sha256": semantic_digest,
        "sha256": content_digest,
        "sidecar": str(sidecar),
    }


def validate_resolved_config_snapshot(config: dict[str, Any]) -> dict[str, str]:
    path = Path(config["resolved_config_path"])
    sidecar = path.with_suffix(path.suffix + ".sha256")
    try:
        expected = sidecar.read_text(encoding="utf-8").split()[0].lower()
    except (FileNotFoundError, IndexError) as exc:
        raise RuntimeError(
            f"Resolved config checksum sidecar is missing or empty: {sidecar}"
        ) from exc
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(
            f"Resolved config snapshot changed: {path} has {actual}, expected {expected}"
        )
    return {"path": str(path), "sha256": actual, "sidecar": str(sidecar)}
