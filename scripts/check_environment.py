"""Report local and AutoDL training-stack availability without importing cloud-only packages by default."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

try:
    from .pipeline_utils import resolve_root
except ImportError:  # pragma: no cover - supports direct script execution
    from pipeline_utils import resolve_root  # type: ignore[no-redef]


PACKAGE_NAMES = ("torch", "deepspeed", "transformers", "vllm", "llamafactory")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=None)
    parser.add_argument("--json", dest="as_json", action="store_true", help="Print machine-readable JSON only.")
    parser.add_argument(
        "--import-cloud",
        action="store_true",
        help="Import deepspeed/vllm/llamafactory as well as checking their module specs.",
    )
    parser.add_argument(
        "--require-cloud",
        action="store_true",
        help="Return a non-zero status if any cloud package is unavailable.",
    )
    return parser.parse_args()


def package_status(name: str, import_cloud: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"available": False, "version": None, "import_error": None}
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        result["import_error"] = f"find_spec: {type(exc).__name__}: {exc}"
        return result
    if spec is None:
        return result
    result["available"] = True
    try:
        result["version"] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        result["version"] = "source/editable or unknown"

    should_import = name in {"torch", "transformers"} or import_cloud
    if should_import:
        try:
            module = importlib.import_module(name)
            result["version"] = getattr(module, "__version__", result["version"])
        except Exception as exc:  # package imports can fail because of missing native CUDA libs
            result["import_error"] = f"{type(exc).__name__}: {exc}"
    return result


def main() -> int:
    args = parse_args()
    root = resolve_root(args.project_root)
    report: dict[str, Any] = {
        "python": {
            "executable": sys.executable,
            "version": platform.python_version(),
            "platform": sys.platform,
            "machine": platform.machine(),
        },
        "uv": shutil.which("uv"),
        "project_root": str(root),
        "packages": {name: package_status(name, args.import_cloud) for name in PACKAGE_NAMES},
        "cuda": {"available": None, "device_count": None, "version": None, "devices": []},
        "llamafactory_source": str(root / "LLaMA-Factory"),
    }

    torch_status = report["packages"]["torch"]
    if torch_status["available"] and not torch_status["import_error"]:
        try:
            torch = importlib.import_module("torch")
            report["cuda"] = {
                "available": bool(torch.cuda.is_available()),
                "device_count": int(torch.cuda.device_count()),
                "version": torch.version.cuda,
                "devices": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
            }
        except Exception as exc:
            report["cuda"]["error"] = f"{type(exc).__name__}: {exc}"

    cloud_names = ("deepspeed", "vllm", "llamafactory")
    missing_cloud = [name for name in cloud_names if not report["packages"][name]["available"]]
    if not args.as_json:
        print(f"Python: {report['python']['executable']} ({report['python']['version']})")
        print(f"Platform: {report['python']['platform']} / {report['python']['machine']}")
        for name, status in report["packages"].items():
            state = "OK" if status["available"] and not status["import_error"] else "MISSING/ERROR"
            detail = status["version"] or status["import_error"] or "not installed"
            print(f"{name:14} {state:13} {detail}")
        print(
            "CUDA: available={available}, devices={device_count}, version={version}, names={devices}".format(
                **report["cuda"]
            )
        )
        if missing_cloud:
            print("Cloud-only packages not installed locally: " + ", ".join(missing_cloud))
            print("Install the AutoDL extra on Linux instead of forcing these packages into Windows.")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.require_cloud and missing_cloud:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
