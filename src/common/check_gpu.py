"""Phase 1.4 - prove the GPU is usable from inside the molshift environment."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
VERSIONS = ROOT / "env" / "versions.txt"
REPORT = ROOT / "reports" / "phase1_gpu_check.txt"


def smi(fields: str) -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return out.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"nvidia-smi unavailable: {exc}"


def _write(checks, env, failed: bool) -> None:
    width = max(len(name) for name, _, _ in checks)
    lines = ["MolShift-CP Phase 1.4 GPU check", ""]
    for name, ok, value in checks:
        lines.append(f"{'PASS' if ok else 'FAIL':5} {name:<{width}}  {value}")
    lines += ["", "VERDICT: " + ("FAIL" if failed else "PASS")]

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    VERSIONS.parent.mkdir(parents=True, exist_ok=True)
    VERSIONS.write_text(json.dumps(env, indent=2) + "\n")
    print("\n".join(lines))


def main() -> int:
    checks: list[tuple[str, bool, str]] = []

    available = torch.cuda.is_available()
    checks.append(("torch.cuda.is_available()", available, str(available)))
    if not available:
        _write(checks, {}, failed=True)
        return 1

    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / 1024**3
    capability = f"{props.major}.{props.minor}"

    checks.append(("device name contains 4050", "4050" in props.name, props.name))
    checks.append(("total VRAM 5.0-6.5 GiB", 5.0 <= vram_gib <= 6.5, f"{vram_gib:.2f} GiB"))
    checks.append(("compute capability >= 8.0", props.major >= 8, capability))

    bf16 = torch.cuda.is_bf16_supported()
    checks.append(("bf16 supported", bf16, str(bf16)))

    # a real matmul on device, checked against CPU so a silent no-op cannot pass
    torch.cuda.reset_peak_memory_stats()
    g = torch.Generator(device="cpu").manual_seed(0)
    a_cpu = torch.randn(512, 512, generator=g)
    b_cpu = torch.randn(512, 512, generator=g)
    a, b = a_cpu.cuda(), b_cpu.cuda()
    out = (a @ b).cpu()
    ref = a_cpu @ b_cpu
    correct = torch.allclose(out, ref, atol=1e-3)
    checks.append(("GPU matmul matches CPU", correct,
                   f"max abs diff {float((out - ref).abs().max()):.2e}"))

    # a larger timed run, to record throughput and peak allocation
    x = torch.randn(4096, 4096, device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        x = x @ x.T / 4096.0
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    checks.append(("peak allocation under 5.5 GiB", peak_gib < 5.5, f"{peak_gib:.2f} GiB"))

    env = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_name": props.name,
        "gpu_vram_gib": round(vram_gib, 2),
        "compute_capability": capability,
        "bf16_supported": bf16,
        "driver_and_cuda": smi("driver_version,name,memory.total"),
        "baseline_thermals": smi("temperature.gpu,clocks.sm,power.draw"),
        "gpu_memory_used_by_others": smi("memory.used"),
        "matmul_4096_x10_seconds": round(elapsed, 3),
        "peak_allocated_gib": round(peak_gib, 2),
    }
    _write(checks, env, failed=any(not ok for _, ok, _ in checks))
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
