#include "../common.cuh"
#include "shared_utils.cuh"
#include <cuda.h>
#include <cuda_runtime.h>

// TMA tile dimensions
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 64;

// WGMMA tile dimensions
constexpr int WGMMA_M = 64;
constexpr int WGMMA_N = BN;
constexpr int WGMMA_K = 16;

// this follows exactly the same format that kernel2 follows
// I'd outline the steps and then see what can be extracted into a generic / common file
//
// steps:
// define the shared mem space for A and B
// define the accumulator
// setup barriers
// loop over work tma block sizes for each warpgroup
// perform the tma load (requires tensor map)
// perform wgmma computation (required shared mem descriptor)
// write the accumulator values to shared memory
//
// so I can move the tensor map creeator to a folder itself
// then the wgmma functions to one
// and the shared memory descriptor function to one
// it also feels like I should be able to make the epilogue more descriptive


static void launch_kernel3(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  // create tensor map A
  CUtensorMap AMap = make_tmap(A, M, K, BM, BK);
  // create tensor map B
  CUtensorMap BMap = make_tmap(B, K, N, BK, BN);

  // launch configuration

  // Each CTA uses one 128-thread warpgroup
  // 4 warps in a warpgroup, 32 threads each
  constexpr int THREADS_PER_BLOCK = 128;

  // grid dimension
  const int m_tiles = (M + BM - 1) / BM;
  const int n_tiles = (N + BN - 1) / BN;

  // launch the kernel
  const dim3 grid(n_tiles, m_tiles);
  kernel3<<<grid, THREADS_PER_BLOCK>>>(M, N, K, AMap, BMap, C);
  CHECK_ERR(cudaGetLastError());
}

int main(void) {
  // Run a correctness check against cuBLAS.
  run_correctness(launch_cublas, launch_kernel3);
  // Run the benchmark on the target GPU.
  return run_benchmark(launch_kernel3);
}
