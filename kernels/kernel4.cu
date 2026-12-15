#include "../common.cuh"

static void launch_kernel4(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  // TODO: Implement kernel4 and launch it here.
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel4);
  return run_benchmark(launch_kernel4);
}
