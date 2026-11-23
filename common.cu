#include "common.cuh"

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

int run_correctness(MatmulLauncher reference, MatmulLauncher target) {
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
  half *C_reference_h = (half *) malloc(bytes_c);
  half *C_target_h = (half *) malloc(bytes_c);
  if (C_reference_h == nullptr || C_target_h == nullptr) {
    fprintf(stderr, "host allocation failed\n");
    exit(EXIT_FAILURE);
  }

  half *A_d, *B_d, *C_d;
  CHECK_ERR(cudaMalloc(&A_d, bytes_a));
  CHECK_ERR(cudaMalloc(&B_d, bytes_b));
  CHECK_ERR(cudaMalloc(&C_d, bytes_c));
  CHECK_ERR(cudaMemcpy(A_d, A_h, bytes_a, cudaMemcpyHostToDevice));
  CHECK_ERR(cudaMemcpy(B_d, B_h, bytes_b, cudaMemcpyHostToDevice));

  reference(M, N, K, alpha, beta, A_d, B_d, C_d);
  CHECK_ERR(cudaGetLastError());
  CHECK_ERR(cudaDeviceSynchronize());
  CHECK_ERR(cudaMemcpy(C_reference_h, C_d, bytes_c, cudaMemcpyDeviceToHost));

  target(M, N, K, alpha, beta, A_d, B_d, C_d);
  CHECK_ERR(cudaGetLastError());
  CHECK_ERR(cudaDeviceSynchronize());
  CHECK_ERR(cudaMemcpy(C_target_h, C_d, bytes_c, cudaMemcpyDeviceToHost));

  compare_arr(C_reference_h, C_target_h, size_c, EPSILON);

  CHECK_ERR(cudaFree(A_d));
  CHECK_ERR(cudaFree(B_d));
  CHECK_ERR(cudaFree(C_d));
  free(A_h);
  free(B_h);
  free(C_reference_h);
  free(C_target_h);
  return EXIT_SUCCESS;
}
