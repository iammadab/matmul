#include "../common.cuh"
#include "shared_utils.cuh"
#include "wgmma.cuh"
#include <cuda.h>
#include <cuda/barrier>
#include <cuda_runtime.h>
#include <utility>

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

// TMA tile dimensions
constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 64;

// WGMMA tile dimensions
constexpr int WGMMA_M = 64;
constexpr int WGMMA_N = BN;
constexpr int WGMMA_K = 16;

__global__ void kernel3(
    int M, int N, int K,
    const __grid_constant__ CUtensorMap AMap,
    const __grid_constant__ CUtensorMap BMap,
    half *C) {
  
  // define the shared memory space for A and B
  __shared__ alignas(128) half sA[BM * BK];
  __shared__ alignas(128) half sB[BK * BN];

  // initialize result accumulators for each thead
  float acc[BM / WGMMA_M][WGMMA_N / 2] = {};

  // define synchronization barriers for A and B shared memory load
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier loadA;
  __shared__ barrier loadB;

  // only thread 0 participates in the TMA barriers;
  // the CTA-wide sync releases the remaining threads once both transfers have completed.
  if (threadIdx.x == 0) {
    init(&loadA, 1);
    init(&loadB, 1);
    cde::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  // compute the number of blocks in the K dimension
  // this determines the number of phases per output tile
  int no_blocks_k_dim = (K + BK - 1) / BK;

  // no of blocks in the M and N dimension
  const int tile_m = blockIdx.y;
  const int tile_n = blockIdx.x;

  // use TMA to load, then perform the WGMMA computations
  for (int phase = 0; phase < no_blocks_k_dim; phase++) {
    if (threadIdx.x == 0) {
      // trigger the async TMA load for A
      cde::cp_async_bulk_tensor_2d_global_to_shared(sA, &AMap, phase * BK, tile_m * BM, loadA);
      auto aToken = cuda::device::barrier_arrive_tx(loadA, 1, sizeof(sA));
      
      // trigger the async TMA load for B
      cde::cp_async_bulk_tensor_2d_global_to_shared(sB, &BMap, phase * BK, tile_n * BN, loadB);
      auto bToken = cuda::device::barrier_arrive_tx(loadB, 1, sizeof(sB));

      // block on the TMA load
      // (this is not good because we don't take advantage of the async nature)
      loadA.wait(std::move(aToken));
      loadB.wait(std::move(bToken));
    }

    // all other threads need to wait until thread 0 has observed both TMA completions
    __syncthreads();

    // now we perform the WGMMA computation
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");

    // determine the number of WGMMA computations
    int no_wgmma_tiles = (BK + WGMMA_K - 1) / WGMMA_K;

    // our output tile is 128 x 128
    // but the wgmma instruction we use is m64n128k16
    // which computes a 64 x 128 output
    // this means we also need to iterate on the M dimension
    for (int m_tile = 0; m_tile < BM / WGMMA_M; m_tile++) {
      // for each M tile we perform the wgmma computation
      for (int offset = 0; offset < no_wgmma_tiles; offset++) {
        uint64_t desc_a = shared_mem_descriptor(
            &sA[m_tile * WGMMA_M * BK + offset * WGMMA_K], BK);
        uint64_t desc_b = shared_mem_descriptor(
            &sB[offset * WGMMA_K], BK);
        wgmma128(acc[m_tile], desc_a, desc_b);
      }
    }

    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }

  // write the accumulator values to global memory
  const int tid = threadIdx.x;
  const int warp_id = tid / 32;
  const int lane_id = tid % 32;

  for (int m_tile = 0; m_tile < BM / WGMMA_M; m_tile++) {
    for (int reg_id = 0; reg_id < WGMMA_N / 2; reg_id++) {
      const int row =
          16 * warp_id + (lane_id / 4) + ((reg_id / 2) % 2) * 8;
      const int col =
          (reg_id / 4) * 8 + (lane_id % 4) * 2 + (reg_id % 2);

      const int c_row =
          blockIdx.y * BM + m_tile * WGMMA_M + row;
      const int c_col = blockIdx.x * BN + col;

      if (c_row < M && c_col < N) {
        C[c_row * N + c_col] = __float2half(acc[m_tile][reg_id]);
      }
    }
  }

}

static void launch_kernel3(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  // create tensor map A
  CUtensorMap AMap = make_tmap(A, M, K, BM, BK);
  // create tensor map B
  // B is column-major [K, N], so K is the contiguous/inner dimension.
  CUtensorMap BMap = make_tmap(B, N, K, BN, BK);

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
