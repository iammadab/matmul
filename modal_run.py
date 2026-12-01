import gzip
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess

import modal


app = modal.App("matmul")
benchmark_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12"
    )
)
profile_image = (
    benchmark_image.apt_install("nsight-compute-2026.4.0")
)
benchmark_image = benchmark_image.add_local_dir(".", remote_path="/root/matmul")
profile_image = profile_image.add_local_dir(".", remote_path="/root/matmul")

TARGETS = {
    "cublas": {
        "source": "cublas_benchmark.cu",
        "arch": "sm_90a",
        "with_cublas_reference": False,
        "profile_launch_skip": 3,
    },
    "kernel2": {
        "source": "kernels/kernel2.cu",
        "arch": "sm_90a",
        "with_cublas_reference": True,
        # Skip cuBLAS + Kernel 2 correctness launches and three warmups.
        "profile_launch_skip": 5,
    },
}


def build_benchmark(target: str) -> str:
    config = TARGETS[target]
    sources = ["/root/matmul/common.cu"]
    command = ["nvcc", "-std=c++17", f"-arch={config['arch']}"]

    if config["with_cublas_reference"]:
        command.append("-DMATMUL_NO_MAIN")
        sources.append("/root/matmul/cublas_benchmark.cu")

    sources.append(f"/root/matmul/{config['source']}")
    executable = f"/tmp/{target}_benchmark"
    subprocess.run(
        command + sources + ["-lcublas", "-o", executable],
        check=True,
    )
    return executable


@app.function(image=benchmark_image, gpu="H100", timeout=1800)
def benchmark_remote(target: str):
    executable = build_benchmark(target)
    result = subprocess.run(
        [executable],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


@app.function(image=profile_image, gpu="H100", timeout=1800)
def profile_remote(target: str):
    executable = build_benchmark(target)
    report_base = f"/tmp/{target}"
    subprocess.run(
        [
            "ncu",
            "--set",
            "full",
            "--target-processes",
            "all",
            "--clock-control",
            "none",
            "--launch-skip",
            str(TARGETS[target]["profile_launch_skip"]),
            "--launch-count",
            "1",
            "-f",
            "--export",
            report_base,
            executable,
        ],
        check=True,
    )
    reports = list(Path("/tmp").glob(f"{target}.ncu-rep*"))
    if len(reports) != 1:
        raise RuntimeError("expected one Nsight Compute report")
    return gzip.compress(reports[0].read_bytes())


@app.local_entrypoint()
def main(*args: str):
    if len(args) == 0:
        operation = "benchmark"
        target = "cublas"
    elif len(args) == 2:
        operation, target = args
    else:
        raise ValueError("usage: benchmark|profile cublas|kernel2")

    print(f"operation: {operation} {target}")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path("benchmarks")
    output_dir.mkdir(exist_ok=True)

    if target not in TARGETS:
        available = ", ".join(TARGETS)
        raise ValueError(f"unknown target {target!r}; available targets: {available}")

    if operation == "benchmark":
        output = benchmark_remote.remote(target)
        output_path = output_dir / f"{target}-{timestamp}.txt"
        output_path.write_text(output)
        print(output, end="")
        print(f"saved benchmark output to {output_path}")
        return

    if operation == "profile":
        compressed_report = profile_remote.remote(target)
        report = gzip.decompress(compressed_report)
        report_path = (output_dir / f"{target}-{timestamp}.ncu-repz").resolve()
        report_path.write_bytes(report)
        ncu_ui = shutil.which("ncu-ui")
        if ncu_ui is None:
            raise RuntimeError("ncu-ui is not installed or is not on PATH")
        subprocess.Popen([ncu_ui, str(report_path)])
        print(f"wrote and opened {report_path}")
        return

    raise ValueError("operation must be benchmark or profile")
