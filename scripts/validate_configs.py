"""Check YAML/DeepSpeed configs and common LLaMA-Factory option typos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

try:
    from .pipeline_utils import resolve_root
except ImportError:  # pragma: no cover
    from pipeline_utils import resolve_root  # type: ignore[no-redef]


REQUIRED_BY_CONFIG = {
    "sft_lora.yaml": {"model_name_or_path", "stage", "finetuning_type", "dataset_dir", "dataset", "deepspeed"},
    "sft_qlora.yaml": {"model_name_or_path", "quantization_bit", "stage", "finetuning_type", "dataset_dir", "dataset"},
    "dpo_lora.yaml": {"model_name_or_path", "adapter_name_or_path", "stage", "finetuning_type", "dataset_dir", "dataset"},
    "infer_vllm.yaml": {"model_name_or_path", "template", "infer_backend"},
    "infer_huggingface.yaml": {"model_name_or_path", "template", "infer_backend"},
}

# This is deliberately a narrow typo detector, not a replacement for the
# installed LLaMA-Factory argument parser.
KNOWN_TYPO_KEYS = {"deepseed", "deepspeedd", "ddP_find_unused_parameters", "ddp_find_unused_paramters"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = resolve_root(args.project_root)
    config_dir = root / "configs"
    errors: list[str] = []
    try:
        import yaml
    except ImportError as exc:
        print(f"PyYAML is required to validate YAML configs: {exc}")
        return 2

    parsed: dict[str, dict[str, Any]] = {}
    for path in sorted(config_dir.glob("*.yaml")):
        try:
            value = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        if not isinstance(value, dict):
            errors.append(f"{path.name}: top-level YAML value must be a mapping")
            continue
        parsed[path.name] = value
        missing = REQUIRED_BY_CONFIG.get(path.name, set()) - set(value)
        if missing:
            errors.append(f"{path.name}: missing keys {sorted(missing)}")
        typos = KNOWN_TYPO_KEYS & set(value)
        if typos:
            errors.append(f"{path.name}: suspicious keys {sorted(typos)}")
        if value.get("deepspeed"):
            ds_path = root / str(value["deepspeed"])
            if not ds_path.is_file():
                errors.append(f"{path.name}: deepspeed file does not exist: {ds_path}")

    for path in sorted(config_dir.glob("*.json")):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{path.name}: invalid JSON: {exc}")

    report = {"config_count": len(parsed), "errors": errors, "configs": sorted(parsed)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
