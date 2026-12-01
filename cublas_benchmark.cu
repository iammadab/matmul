#include "common.cuh"

#include <cublas_v2.h>

#define CUBLAS_CHECK(call) do {                                              \
    cublasStatus_t _status = (call);                                        \
    if (_status != CUBLAS_STATUS_SUCCESS) {                                  \
      fprintf(stderr, "cuBLAS error: %d in %s at line %d\n",               \
              (int) _status, __FILE__, __LINE__);                            \
      exit(EXIT_FAILURE);                                                    \
    }                                                                        \
  } while (0)

void launch_cublas(int M, int N, int K, float alpha, float beta,
                   const half *A, const half *B, half *C) {
  static cublasHandle_t handle = nullptr;
  if (handle == nullptr) {
    CUBLAS_CHECK(cublasCreate(&handle));
  }

  CUBLAS_CHECK(cublasGemmEx(
      handle,
      CUBLAS_OP_N,
      CUBLAS_OP_N,
      N, M, K,
      &alpha,
      B, CUDA_R_16F, N,
      A, CUDA_R_16F, K,
      &beta,
      C, CUDA_R_16F, N,
      CUDA_R_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

#ifndef MATMUL_NO_MAIN
int main(void) {
  return run_benchmark(launch_cublas);
}
#endif
