import subprocess

import modal


app = modal.App("matmul")
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04")
    .apt_install("nsight-compute")
    .add_local_dir(".", remote_path="/root/matmul")
)
results = modal.Volume.from_name("matmul-results", create_if_missing=True)


@app.function(image=image, gpu="H100", timeout=1800, volumes={"/results": results})
def profile_cublas():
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
    subprocess.run(
        [
            "ncu",
            "--set",
            "full",
            "--target-processes",
            "all",
            "--export",
            "/results/cublas",
            "/tmp/cublas_benchmark",
        ],
        check=True,
    )
    results.commit()
    return "saved /results/cublas.ncu-rep"
