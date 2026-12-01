#ifndef MATMUL_COMMON_CUH
#define MATMUL_COMMON_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK_ERR(resp) do {                                                \
    cudaError_t _err = (resp);                                              \
    if (_err != cudaSuccess) {                                               \
      fprintf(stderr, "%s in %s at line %d\n",                             \
              cudaGetErrorString(_err), __FILE__, __LINE__);                \
      exit(EXIT_FAILURE);                                                    \
    }                                                                        \
  } while (0)

#define EPSILON 1e-2f

typedef void (*MatmulLauncher)(int M, int N, int K, float alpha, float beta,
                               const half *A, const half *B, half *C);

void launch_cublas(int M, int N, int K, float alpha, float beta,
                   const half *A, const half *B, half *C);

static inline half *rand_init(size_t size) {
  half *array = (half *) malloc(size * sizeof(*array));
  if (array == nullptr) {
    fprintf(stderr, "host allocation failed\n");
    exit(EXIT_FAILURE);
  }

  for (size_t i = 0; i < size; ++i) {
    const float value = 2.0f * (float) rand() / RAND_MAX - 1.0f;
    array[i] = __float2half(value);
  }
  return array;
}

static inline void compare_arr(const half *expected, const half *actual,
                               size_t size, float eps) {
  float max_abs_diff = 0.0f;
  float max_relative_diff = 0.0f;

  for (size_t i = 0; i < size; ++i) {
    const float expected_value = __half2float(expected[i]);
    const float actual_value = __half2float(actual[i]);
    const float diff = fabsf(expected_value - actual_value);
    const float scale = fmaxf(1.0f, fabsf(expected_value));
    const float relative_diff = diff / scale;

    max_abs_diff = fmaxf(max_abs_diff, diff);
    max_relative_diff = fmaxf(max_relative_diff, relative_diff);
    if (!isfinite(actual_value) || diff > eps * scale) {
      fprintf(stderr,
              "result mismatch at index %zu: expected=%g actual=%g "
              "diff=%g relative_diff=%g\n",
              i, expected_value, actual_value, diff, relative_diff);
      exit(EXIT_FAILURE);
    }
  }

  printf("max absolute error: %g\n", max_abs_diff);
  printf("max relative error: %g\n", max_relative_diff);
}

int run_benchmark(MatmulLauncher launch);
int run_correctness(MatmulLauncher reference, MatmulLauncher target);

#endif
