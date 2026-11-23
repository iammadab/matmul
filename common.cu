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

static void launch_cublas(int M, int N, int K, float alpha, float beta,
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

static inline float benchmark(MatmulLauncher launch, int M, int N, int K,
                              float alpha, float beta, const half *A,
                              const half *B, half *C, int warmup_count,
                              int repeat_count, half *C_h,
                              size_t bytes_c) {
  int i;
  cudaEvent_t start, stop;

  for (i = 0; i < warmup_count; ++i) {
    launch(M, N, K, alpha, beta, A, B, C);
  }
  CHECK_ERR(cudaGetLastError());
  CHECK_ERR(cudaDeviceSynchronize());

  CHECK_ERR(cudaEventCreate(&start));
  CHECK_ERR(cudaEventCreate(&stop));
  CHECK_ERR(cudaEventRecord(start));
  for (i = 0; i < repeat_count; ++i) {
    launch(M, N, K, alpha, beta, A, B, C);
  }
  CHECK_ERR(cudaEventRecord(stop));
  CHECK_ERR(cudaEventSynchronize(stop));
  CHECK_ERR(cudaGetLastError());

  float milliseconds = 0.0f;
  CHECK_ERR(cudaEventElapsedTime(&milliseconds, start, stop));
  CHECK_ERR(cudaEventDestroy(start));
  CHECK_ERR(cudaEventDestroy(stop));
  CHECK_ERR(cudaMemcpy(C_h, C, bytes_c, cudaMemcpyDeviceToHost));
  return milliseconds / repeat_count;
}

static inline void print_performance(const char *name, float milliseconds,
                                     int M, int N, int K) {
  const double flops = 2.0 * M * N * K;
  const double tflops = flops / (milliseconds * 1.0e9);
  printf("%s: %fms, %f TFLOP/s\n", name, milliseconds, tflops);
}

int run_matmul(MatmulLauncher target_launch) {
  const int M = 4096;
  const int N = M;
  const int K = M;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const size_t size_a = (size_t) M * K;
  const size_t size_b = (size_t) K * N;
  const size_t size_c = (size_t) M * N;
  const size_t bytes_a = size_a * sizeof(half);
  const size_t bytes_b = size_b * sizeof(half);
  const size_t bytes_c = size_c * sizeof(half);

  half *A_h = rand_init(size_a);
  half *B_h = rand_init(size_b);
  half *C_cublas_h = (half *) malloc(bytes_c);
  half *C_target_h = (half *) malloc(bytes_c);
  if (C_cublas_h == nullptr || C_target_h == nullptr) {
    fprintf(stderr, "host allocation failed\n");
    exit(EXIT_FAILURE);
  }

  half *A_d, *B_d, *C_d;
  CHECK_ERR(cudaMalloc(&A_d, bytes_a));
  CHECK_ERR(cudaMalloc(&B_d, bytes_b));
  CHECK_ERR(cudaMalloc(&C_d, bytes_c));
  CHECK_ERR(cudaMemcpy(A_d, A_h, bytes_a, cudaMemcpyHostToDevice));
  CHECK_ERR(cudaMemcpy(B_d, B_h, bytes_b, cudaMemcpyHostToDevice));

  const int warmup_count = 3;
  const int repeat_count = 10;
  printf("benchmarking cublas reference\n");
  const float cublas_ms = benchmark(launch_cublas, M, N, K, alpha, beta,
                                    A_d, B_d, C_d, warmup_count,
                                    repeat_count, C_cublas_h, bytes_c);

  printf("benchmarking target kernel\n");
  const float target_ms = benchmark(target_launch, M, N, K, alpha, beta,
                                    A_d, B_d, C_d, warmup_count,
                                    repeat_count, C_target_h, bytes_c);

  printf("comparing results\n");
  compare_arr(C_cublas_h, C_target_h, size_c, EPSILON);

  print_performance("cublas", cublas_ms, M, N, K);
  print_performance("target", target_ms, M, N, K);

  CHECK_ERR(cudaFree(A_d));
  CHECK_ERR(cudaFree(B_d));
  CHECK_ERR(cudaFree(C_d));
  free(A_h);
  free(B_h);
  free(C_cublas_h);
  free(C_target_h);
  return EXIT_SUCCESS;
}

int run_benchmark(MatmulLauncher launch) {
  const int M = 4096;
  const int N = M;
  const int K = M;
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const size_t size_a = (size_t) M * K;
  const size_t size_b = (size_t) K * N;
  const size_t size_c = (size_t) M * N;
  const size_t bytes_a = size_a * sizeof(half);
  const size_t bytes_b = size_b * sizeof(half);
  const size_t bytes_c = size_c * sizeof(half);
  const int warmup_count = 3;
  const int repeat_count = 10;

  half *A_h = rand_init(size_a);
  half *B_h = rand_init(size_b);
  half *C_h = (half *) malloc(bytes_c);
  if (C_h == nullptr) {
    fprintf(stderr, "host allocation failed\n");
    exit(EXIT_FAILURE);
  }

  half *A_d, *B_d, *C_d;
  CHECK_ERR(cudaMalloc(&A_d, bytes_a));
  CHECK_ERR(cudaMalloc(&B_d, bytes_b));
  CHECK_ERR(cudaMalloc(&C_d, bytes_c));
  CHECK_ERR(cudaMemcpy(A_d, A_h, bytes_a, cudaMemcpyHostToDevice));
  CHECK_ERR(cudaMemcpy(B_d, B_h, bytes_b, cudaMemcpyHostToDevice));

  const float milliseconds = benchmark(
      launch, M, N, K, alpha, beta, A_d, B_d, C_d, warmup_count,
      repeat_count, C_h, bytes_c);
  print_performance("kernel", milliseconds, M, N, K);

  CHECK_ERR(cudaFree(A_d));
  CHECK_ERR(cudaFree(B_d));
  CHECK_ERR(cudaFree(C_d));
  free(A_h);
  free(B_h);
  free(C_h);
  return EXIT_SUCCESS;
}
