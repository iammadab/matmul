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


def build_cublas_benchmark():
    subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-arch=sm_90a",
            "/root/matmul/common.cu",
            "/root/matmul/cublas_benchmark.cu",
            "-lcublas",
            "-o",
            "/tmp/cublas_benchmark",
        ],
        check=True,
    )


def build_kernel2_benchmark():
    subprocess.run(
        [
            "nvcc",
            "-std=c++17",
            "-arch=sm_90a",
            "-DMATMUL_NO_MAIN",
            "/root/matmul/common.cu",
            "/root/matmul/cublas_benchmark.cu",
            "/root/matmul/kernels/kernel2.cu",
            "-lcublas",
            "-o",
            "/tmp/kernel2_benchmark",
        ],
        check=True,
    )


@app.function(image=benchmark_image, gpu="H100", timeout=1800)
def benchmark_cublas_remote():
    build_cublas_benchmark()
    result = subprocess.run(
        ["/tmp/cublas_benchmark"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


@app.function(image=benchmark_image, gpu="H100", timeout=1800)
def benchmark_kernel2_remote():
    build_kernel2_benchmark()
    result = subprocess.run(
        ["/tmp/kernel2_benchmark"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


@app.function(image=profile_image, gpu="H100", timeout=1800)
def profile_cublas_remote():
    build_cublas_benchmark()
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
            "3",
            "--launch-count",
            "1",
            "-f",
            "--export",
            "/tmp/cublas",
            "/tmp/cublas_benchmark",
        ],
        check=True,
    )
    reports = list(Path("/tmp").glob("cublas.ncu-rep*"))
    if len(reports) != 1:
        raise RuntimeError("expected one Nsight Compute report")
    return gzip.compress(reports[0].read_bytes())


@app.function(image=profile_image, gpu="H100", timeout=1800)
def profile_kernel2_remote():
    build_kernel2_benchmark()
    subprocess.run(
        [
            "ncu",
            "--set",
            "full",
            "--target-processes",
            "all",
            "--clock-control",
            "none",
            # Skip cuBLAS + Kernel 2 correctness launches and three warmups.
            "--launch-skip",
            "5",
            "--launch-count",
            "1",
            "-f",
            "--export",
            "/tmp/kernel2",
            "/tmp/kernel2_benchmark",
        ],
        check=True,
    )
    reports = list(Path("/tmp").glob("kernel2.ncu-rep*"))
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

    targets = {
        "cublas": (benchmark_cublas_remote, profile_cublas_remote),
        "kernel2": (benchmark_kernel2_remote, profile_kernel2_remote),
    }
    if target not in targets:
        raise ValueError("target must be cublas or kernel2")

    if operation == "benchmark":
        output = targets[target][0].remote()
        output_path = output_dir / f"{target}-{timestamp}.txt"
        output_path.write_text(output)
        print(output, end="")
        print(f"saved benchmark output to {output_path}")
        return

    if operation == "profile":
        compressed_report = targets[target][1].remote()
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
