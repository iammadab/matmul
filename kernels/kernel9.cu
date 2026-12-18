#include "../common.cuh"

// here we are tryingt o use thread block clusters
// I need to understand what this is supposed to do

static void launch_kernel9(int M, int N, int K, const half *A, const half *B, half *C) {

}

static void launch_cublas_column_major(int M, int N, int K, const half *A, const half *B, half *C) {
  // Row-major C^T has the same memory layout as column-major C.
  launch_cublas(N, M, K, B, A, C);
}

int main(void) {
  run_correctness(launch_cublas_column_major, launch_kernel9);
  return run_benchmark(launch_kernel9);
}
