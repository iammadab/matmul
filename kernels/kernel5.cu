#include "../common.cuh"

__global__ void kernel5() {}

static void launch_kernel5(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  kernel5<<<1, 1>>>();
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel5);
  return run_benchmark(launch_kernel5);
}
