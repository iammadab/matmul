#include "../common.cuh"
#include "shared_utils.cuh"
#include "wgmma.cuh"
#include <cuda.h>
#include <cuda/barrier>
#include <cuda_runtime.h>
#include <utility>

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

// okay I need to understand the main idea behind this kernel
// there is this big issue where we perform one tma load, then we compute and then repeat
// but we could overlap them
// I believe this kernel is trying to target that exact problem
// thinking about it, how do we solve this problem
// we are limited by the buffer size, we load (that takes up shared memory)
// and then we compute (this frees up shared memory)
// for something like this, it is important to know the relative speed on
// loading from mmemory and computing
// to be compute bound you want the latter to take longer, but I don't think
// that might be possible. 
//
// it feels like he is missing an opportunity to do vectorized loads
// the idea is to have some shared queue, then have a consumer and a producer
// have the producer write to the queue, then the consumer reads from it. 
// there needs to be some synchronization to get both of them to work together.
//
// so I need to determine my desired launch configuration
// then determine the synchronization approach
// that should mostly be enough to do this
//
// launch configurations
// given that we really only need on thread to trigger a TMA
// it feels weird that we need two warp groups, I'd try to get away with a single warp
// and then 4 more for the consumer 
// so 5 warps in total as opposed to 8 (per block I guess)
//
//
// the producer 

// TMA tile dimensions
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 64;

// WGMMA tile dimensions
constexpr int WGMMA_M = 64;
constexpr int WGMMA_N = BN;
constexpr int WGMMA_K = 16;

// size of the shared queue for the 
// producer and consumer
constexpr int QSIZE = 7;

__global__ void kernel4(int M, int N, int K, const __grid_constant__ CUtensorMap AMap, const __grid_constant__ CUtensorMap BMap, half *C) {
  // we'd have a queue size that should be the same for A and for B
  // but we need to make sure we don't use all the shared memory space
  // what is the size of the tile loaded via the TMA
  // we have a 128 x 64 * 2 = 16384 ~ 16KB
  // so 32 KB for both a and b
  // meaning we can have a queue size of like 7 i.e. 228 KB / 32 KB
  
  // define the shared buffer for both A and B
  __shared__ alignas(128) half sA[BM * BK * QSIZE];
  __shared__ alignas(128) half sB[BK * BN * QSIZE];

  // so what does the kernel do next? 
  // we still need the accumulator but not all threads will be involved in the computation
  // only the consumer threads should have the accumulator
}

static void launch_kernel4(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  // create tensor map A
  CUtensorMap AMap = make_tmap(A, M, K, BM, BK);
  // create tensor map B
  CUtensorMap BMap = make_tmap(B, N, K, BN, BK);

  // launch configuration

  // I want 4 warps for the consumer and then one warp for the producer
  // so that will be 128 + 32 = 160 threads
  constexpr int THREADS_PER_BLOCK = 160;

  // grid dimension
  const int m_tiles = (M + BM - 1) / BM;
  const int n_tiles = (N + BN - 1) / BN;

  // launch the kernel
  const dim3 grid(n_tiles, m_tiles);
  kernel4<<<grid, THREADS_PER_BLOCK>>>(M, N, K, AMap, BMap, C);
  CHECK_ERR(cudaGetLastError());
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel4);
  return run_benchmark(launch_kernel4);
}
