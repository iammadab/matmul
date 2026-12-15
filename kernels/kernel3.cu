#include "../common.cuh"

static void launch_kernel3(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  // TODO: Implement the kernel and launch it here.
}

int main(void) {
  // Run a correctness check against cuBLAS.
  run_correctness(launch_cublas, launch_kernel3);
  // Run the benchmark on the target GPU.
  return run_benchmark(launch_kernel3);
}
