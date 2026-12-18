#include "../common.cuh"

__global__ void kernel7() {}

static void launch_kernel7(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  kernel7<<<1, 1>>>();
  CHECK_ERR(cudaGetLastError());
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel7);
  return run_benchmark(launch_kernel7);
}
