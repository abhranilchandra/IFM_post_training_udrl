"""Repair Gemma2 HF exports that are missing post-attention/feed-forward norms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import safetensors.torch
import torch
from safetensors import safe_open


def _model_files(model_dir: Path) -> list[Path]:
    return sorted(p for p in model_dir.glob("*.safetensors") if p.is_file())


def _weight_file_for_key(model_dir: Path, key: str) -> Path:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        filename = index.get("weight_map", {}).get(key)
        if filename:
            return model_dir / filename

    for path in _model_files(model_dir):
        with safe_open(path, framework="pt", device="cpu") as handle:
            if key in handle.keys():
                return path
    raise KeyError(f"Could not find {key} in {model_dir}")


def _read_tensor(model_dir: Path, key: str) -> torch.Tensor:
    path = _weight_file_for_key(model_dir, key)
    with safe_open(path, framework="pt", device="cpu") as handle:
        return handle.get_tensor(key)


def _load_export_tensors(export_dir: Path) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    for path in _model_files(export_dir):
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
    return tensors


def _write_single_shard(export_dir: Path, tensors: dict[str, torch.Tensor]) -> None:
    for path in _model_files(export_dir):
        path.unlink()

    filename = "model-00000-of-00001.safetensors"
    output_path = export_dir / filename
    safetensors.torch.save_file(tensors, output_path)

    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": {key: filename for key in sorted(tensors)},
    }
    (export_dir / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )


def repair_gemma2_export(export_dir: Path, origin_hf_dir: Path) -> int:
    config_path = export_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json in {export_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("model_type") != "gemma2":
        print(f"Skipping repair: model_type={config.get('model_type')!r}")
        return 0

    num_layers = int(config["num_hidden_layers"])
    required = []
    for layer_idx in range(num_layers):
        required.append(f"model.layers.{layer_idx}.post_attention_layernorm.weight")
        required.append(f"model.layers.{layer_idx}.post_feedforward_layernorm.weight")

    tensors = _load_export_tensors(export_dir)
    missing = [key for key in required if key not in tensors]
    if not missing:
        print("Gemma2 HF export already contains post layernorm tensors.")
        return 0

    print(f"Repairing Gemma2 HF export: adding {len(missing)} missing post layernorm tensors.")
    for key in missing:
        tensors[key] = _read_tensor(origin_hf_dir, key)

    _write_single_shard(export_dir, tensors)
    print(f"Repaired Gemma2 HF export: {export_dir}")
    return len(missing)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--origin-hf-dir", type=Path, required=True)
    args = parser.parse_args()
    repair_gemma2_export(args.export_dir, args.origin_hf_dir)


if __name__ == "__main__":
    main()
