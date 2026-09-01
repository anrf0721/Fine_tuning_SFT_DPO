"""Run and validate the local 60-step QLoRA DPO smoke test."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "configs" / "dpo_lora_local_3060.yaml"
OUTPUT_DIR = ROOT_DIR / "finetuned" / "dpo_local_3060"


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a command while preserving its output for diagnostics."""
    return subprocess.run(
        command,
        cwd=ROOT_DIR,
        text=True,
        capture_output=True,
        check=False,
    )


def check_gpu() -> None:
    print("=== 1. Check local GPU environment ===")
    print(f"Python executable: {sys.executable}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"PyTorch compiled CUDA version: {torch.version.cuda or 'none'}")

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        print("[ERROR] nvidia-smi was not found on PATH.")
        print("Install the NVIDIA driver and ensure nvidia-smi is available.")
        sys.exit(1)

    smi_result = run_command(
        [
            nvidia_smi,
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv",
        ]
    )

    if smi_result.returncode != 0:
        print("[ERROR] nvidia-smi could not access the NVIDIA driver.")
        if smi_result.stderr.strip():
            print(smi_result.stderr.strip())
        print("Confirm that the NVIDIA driver is installed and the GPU is visible.")
        sys.exit(1)

    print("nvidia-smi GPU information:")
    print(smi_result.stdout.strip())

    if not torch.cuda.is_available():
        print("[ERROR] PyTorch cannot access CUDA.")
        if torch.version.cuda is None:
            print(
                "This environment has a CPU-only PyTorch build. "
                "Install a CUDA-enabled PyTorch build."
            )
        else:
            print(
                "PyTorch was built with CUDA, but no usable CUDA device was detected. "
                "Check the NVIDIA driver, CUDA/PyTorch compatibility, and active environment."
            )
        print("")
        print("Verify the active environment with:")
        print(f'  "{sys.executable}" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"')
        sys.exit(1)

    device_count = torch.cuda.device_count()
    device_name = torch.cuda.get_device_name(0)
    total_memory_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
    )

    print(f"Detected GPU: {device_name} ({device_count} CUDA device(s))")
    print(f"GPU memory: {total_memory_gb:.2f} GB")


def find_training_command() -> list[str]:
    """Select a CLI executable or module from the active Python environment."""
    cli_path = shutil.which("llamafactory-cli")
    if cli_path is not None:
        print(f"Using LLaMA-Factory CLI: {cli_path}")
        return [cli_path, "train", str(CONFIG_PATH)]

    import_check = run_command(
        [sys.executable, "-c", "import llamafactory"]
    )
    if import_check.returncode != 0:
        print("[ERROR] LLaMA-Factory is not installed in the active Python environment.")
        print(f"Python executable: {sys.executable}")
        print("Install it in this environment with:")
        print(f'  "{sys.executable}" -m pip install llamafactory')
        if import_check.stderr.strip():
            print("")
            print("Import diagnostic:")
            print(import_check.stderr.strip())
        sys.exit(1)

    print("Using LLaMA-Factory module: python -m llamafactory.cli")
    return [
        sys.executable,
        "-m",
        "llamafactory.cli",
        "train",
        str(CONFIG_PATH),
    ]


def run_training() -> None:
    print("")
    print("=== 2. Start 60-step local DPO smoke training ===")

    if not CONFIG_PATH.is_file():
        print(f"[ERROR] Training configuration was not found: {CONFIG_PATH}")
        sys.exit(1)

    command = find_training_command()
    print(f"Executing: {' '.join(command)}")

    result = subprocess.run(command, cwd=ROOT_DIR)
    if result.returncode != 0:
        print(f"[ERROR] Training exited with code {result.returncode}.")
        sys.exit(result.returncode)


def check_artifacts() -> None:
    print("")
    print("=== 3. Check generated LoRA artifacts ===")

    adapter_weights = OUTPUT_DIR / "adapter_model.safetensors"
    adapter_config = OUTPUT_DIR / "adapter_config.json"
    missing_files = [
        path for path in (adapter_weights, adapter_config) if not path.is_file()
    ]

    if missing_files:
        print(
            "[ERROR] Training completed, but the expected LoRA artifacts "
            f"were not found in {OUTPUT_DIR}."
        )
        for path in missing_files:
            print(f"Missing: {path}")
        sys.exit(1)

    print(f"[SUCCESS] LoRA adapter was saved to: {OUTPUT_DIR}")
    print(f" - {adapter_weights.name}")
    print(f" - {adapter_config.name}")


def check_inference() -> None:
    print("")
    print("=== 4. Reload DPO adapter and run one smoke inference ===")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = "E:/尚硅谷/software/model_qwen3_06B"
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, str(OUTPUT_DIR), is_trainable=False)
    model.eval()
    messages = [
        {"role": "system", "content": "你是由小鹏汽车打造的官方AI智能客服顾问「小P」。请以亲和、专业、严谨且富有科技感的语气为鹏友解答疑问，遵循分点解答并附带小P温馨提示。"},
        {"role": "user", "content": "小P，锁车后外后视镜没有自动折叠，怎么办？"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    if not text:
        print("[ERROR] DPO model produced empty text.")
        sys.exit(1)
    print("DPO smoke output:")
    print(text[:500])
    print("[SUCCESS] DPO adapter reloaded and generated text.")


if __name__ == "__main__":
    check_gpu()
    run_training()
    check_artifacts()
    check_inference()
