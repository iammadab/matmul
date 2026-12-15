#include "../common.cuh"
#include "shared_utils.cuh"
#include "wgmma.cuh"
#include <cuda.h>
#include <cuda/barrier>
#include <utility>

using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace cde = cuda::device::experimental;

// TMA tile dimensions
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 64;

// WGMMA tile dimensions
constexpr int WGMMA_M = 64;
constexpr int WGMMA_N = 64;
constexpr int WGMMA_K = 16;

__global__ void kernel2(
    int M, int N, int K,
    const __grid_constant__ CUtensorMap AMap,
    const __grid_constant__ CUtensorMap BMap,
    half *C) {

  // define the shared memory space for A and B
  __shared__ alignas(128) half sA[BM * BK];
  __shared__ alignas(128) half sB[BK * BN];

  // initialize result accumulators for each thread
  // i.e (WGMMA_M * WGMMA_N) / 128 == WGMMA_N / 2
  // since WGMMA_M is always 64 for hopper 
  float acc[WGMMA_N / 2] = {};
  
  // define synchronization barriers for A and B shared memory load
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier loadA;
  __shared__ barrier loadB;

  // Only thread 0 participates in the TMA barriers; the CTA-wide sync below
  // releases the remaining threads once both transfers have completed.
  if (threadIdx.x == 0) {
    init(&loadA, 1);
    init(&loadB, 1);
    cde::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  // now we need to trigger the tma loads and process the loaded tiles
  // this will need to be done one 64 x 64 tile at a time
  // there will be a set number of blocks needed and this will
  // be based on M and N
  int no_block_k_dim = (K + BK - 1) / BK;

  // using 2D block tiling
  const int tile_m = blockIdx.y;
  const int tile_n = blockIdx.x;


  // load and perform the wgmma computation
  for (int phase = 0; phase < no_block_k_dim; phase++) {
    if (threadIdx.x == 0) {
      cde::cp_async_bulk_tensor_2d_global_to_shared(
          sA, &AMap, phase * BK, tile_m * BM, loadA);
      auto aToken = cuda::device::barrier_arrive_tx(loadA, 1, sizeof(sA));

      cde::cp_async_bulk_tensor_2d_global_to_shared(
          sB, &BMap, phase * BK, tile_n * BN, loadB);
      auto bToken = cuda::device::barrier_arrive_tx(loadB, 1, sizeof(sB));

      loadA.wait(std::move(aToken));
      loadB.wait(std::move(bToken));
    }

    // Wait until thread 0 has observed both TMA completions before any thread
    // consumes the shared-memory tiles.
    __syncthreads();

    // wgmma computation
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");

    for (int offset = 0; offset < 4; offset++) {
      uint64_t desc_a = shared_mem_descriptor(
          &sA[offset * WGMMA_K], BK);
      uint64_t desc_b = shared_mem_descriptor(
          &sB[offset * WGMMA_K], BK);
      wgmma64(acc, desc_a, desc_b);
    }
    
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }


  // write accumulator values to global memory

  int tid = threadIdx.x;
  int warp_id = tid / 32;
  int lane_id = tid % 32;

  for(int reg_id = 0; reg_id < 32; reg_id++) {
    int row = 16 * warp_id + (lane_id / 4) + ((reg_id / 2) % 2) * 8;
    int col = (reg_id / 4) * 8 + (lane_id % 4) * 2 + (reg_id % 2);

    int c_row = blockIdx.y * BM + row;
    int c_col = blockIdx.x * BN + col;

    if (c_row < M && c_col < N) {
      C[c_row * N + c_col] = acc[reg_id];
    }
  }
}

static void launch_kernel2(int M, int N, int K, const half *A, const half *B, half *C) {
  // create a tensor map
  CUtensorMap AMap = make_tmap(A, M, K, BM, BK);
  // create b tensor map
  // B is column-major [K, N], so K is the contiguous/inner dimension.
  CUtensorMap BMap = make_tmap(B, N, K, BN, BK);

  // launch configuration
  
  // Each CTA uses one 128-thread warpgroup.
  // 4 warps in a warpgroup, 32 threads each
  constexpr int THREADS_PER_BLOCK = 128;

  // grid dimension
  const int m_tiles = (M + BM - 1) / BM;
  const int n_tiles = (N + BN - 1) / BN;

  // launch the kernel
  const dim3 grid(n_tiles, m_tiles);
  kernel2<<<grid, THREADS_PER_BLOCK>>>(M, N, K, AMap, BMap, C);
  CHECK_ERR(cudaGetLastError());
}

int main(void) {
  // run a correctness check against cublas
  run_correctness(launch_cublas, launch_kernel2);
  // run the benchmark on the target GPU
  return run_benchmark(launch_kernel2);
}
