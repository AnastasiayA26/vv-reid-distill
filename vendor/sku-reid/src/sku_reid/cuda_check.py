from __future__ import annotations

import os
import shutil
import subprocess
import sys

import torch


def _run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, check=False)
        if p.stdout.strip():
            print(p.stdout.strip())
        if p.stderr.strip():
            print(p.stderr.strip(), file=sys.stderr)
        print(f"exit={p.returncode}")
    except Exception as exc:
        print(f"failed: {exc}")


def main():
    print("=== PyTorch CUDA diagnostic ===")
    print(f"python: {sys.version.split()[0]}")
    print(f"torch: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print(f"NVIDIA_VISIBLE_DEVICES: {os.environ.get('NVIDIA_VISIBLE_DEVICES', '<unset>')}")
    print(f"device_count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}; VRAM={p.total_memory / 1024**3:.2f} GiB; cc={p.major}.{p.minor}")

    nvsmi = shutil.which("nvidia-smi")
    print(f"nvidia-smi: {nvsmi or '<not found>'}")
    if nvsmi:
        _run([nvsmi, "--query-gpu=name,driver_version,memory.total,memory.used", "--format=csv,noheader"])

    if not torch.cuda.is_available():
        print("\nERROR: CUDA is not available to PyTorch.")
        print("Docker: recreate the container with --gpus all; verify `docker exec <container> nvidia-smi` works.")
        print("PyTorch: verify you installed a CUDA wheel, not a CPU-only build.")
        raise SystemExit(2)

    x = torch.randn((2048, 2048), device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print(f"CUDA tensor test: OK, mean={float(y.mean()):.6f}")
    print(f"allocated={torch.cuda.memory_allocated()/1024**2:.1f} MiB, reserved={torch.cuda.memory_reserved()/1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
