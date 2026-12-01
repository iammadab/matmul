#include "../common.cuh"

// Defined in cublas_benchmark.cu when built with MATMUL_NO_MAIN.
void launch_cublas(int M, int N, int K, float alpha, float beta,
                   const half *A, const half *B, half *C);

// TODO: Implement Kernel 2: tensor-core matmul using TMA and an epilogue.
// The host launcher should prepare any required tensor maps/resources and
// launch the kernel for the requested matrix dimensions.
static void launch_kernel2(int M, int N, int K, float alpha, float beta,
                           const half *A, const half *B, half *C) {
  (void) M;
  (void) N;
  (void) K;
  (void) alpha;
  (void) beta;
  (void) A;
  (void) B;
  (void) C;

  // TODO: Launch the Kernel 2 implementation.
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel2);
  return run_benchmark(launch_kernel2);
}
