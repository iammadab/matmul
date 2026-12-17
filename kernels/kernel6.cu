#include "../common.cuh"

__global__ void kernel6() {}

static void launch_kernel6(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  kernel6<<<1, 1>>>();
  CHECK_ERR(cudaGetLastError());
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel6);
  return run_benchmark(launch_kernel6);
}
