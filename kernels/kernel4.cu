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

// size of the shared queue for the 
// producer and consumer
constexpr int QSIZE = 2;

// Keep all TMA destinations at the origin of the 128B swizzle pattern.
constexpr int SWIZZLE_ALIGNMENT = 1024;
static_assert((BM * BK * sizeof(half)) % SWIZZLE_ALIGNMENT == 0);
static_assert((BK * BN * sizeof(half)) % SWIZZLE_ALIGNMENT == 0);

struct SharedTiles {
  alignas(SWIZZLE_ALIGNMENT) half A[BM * BK * QSIZE];
  alignas(SWIZZLE_ALIGNMENT) half B[BK * BN * QSIZE];
};

static __device__ __forceinline__ void wait_for_phase(uint64_t* mbarrier,
                                                     uint32_t phase) {
  while (!cuda::ptx::mbarrier_try_wait_parity(mbarrier, phase)) {
  }
}

__global__ void kernel4(int M, int N, int K, const __grid_constant__ CUtensorMap AMap, const __grid_constant__ CUtensorMap BMap, half *C) {
  // we'd have a queue size that should be the same for A and for B
  // but we need to make sure we don't use all the shared memory space
  // what is the size of the tile loaded via the TMA
  // we have a 128 x 64 * 2 = 16384 ~ 16KB
  // so 32 KB for both a and b
  // meaning we can have a queue size of like 7 i.e. 228 KB / 32 KB
  
  // Dynamic shared storage for the A and B tile queues.
  extern __shared__ __align__(SWIZZLE_ALIGNMENT) unsigned char dynamic_smem[];
  auto* shared_tiles = reinterpret_cast<SharedTiles*>(dynamic_smem);
  half* sA = shared_tiles->A;
  half* sB = shared_tiles->B;

  // initialize the result accumulator for each thread
  float acc[BM / WGMMA_M][WGMMA_N / 2] = {};

  // init synchronization barriers
  // the producer waits on empty and arrives on full
  // the consumer waits on full and arrives on empty
  __shared__ uint64_t full[QSIZE];
  __shared__ uint64_t empty[QSIZE];

  if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; i++) {
      cuda::ptx::mbarrier_init(&full[i], 1);
      cuda::ptx::mbarrier_init(&empty[i], 1);
    }
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }
  __syncthreads();

  if (threadIdx.x > 127) {
    // Producer warp: thread 128 is the sole producer representative.
    if (threadIdx.x == 128) {
      const int no_blocks_k_dim = (K + BK - 1) / BK;
      constexpr uint32_t BYTES_A = BM * BK * sizeof(half);
      constexpr uint32_t BYTES_B = BK * BN * sizeof(half);

      for (int k_tile = 0; k_tile < no_blocks_k_dim; ++k_tile) {
        const int queue_position = k_tile % QSIZE;
        const uint32_t generation = k_tile / QSIZE;

        // Each slot starts empty; reuse waits for the preceding empty phase.
        if (generation > 0) {
          const uint32_t empty_phase = (generation - 1) & 1;
          wait_for_phase(&empty[queue_position], empty_phase);
        }

        half* tile_a = &sA[queue_position * BM * BK];
        half* tile_b = &sB[queue_position * BK * BN];
        const uint32_t tx_bytes = BYTES_A + BYTES_B;

        cuda::ptx::mbarrier_arrive_expect_tx(
            cuda::ptx::sem_release, cuda::ptx::scope_cta,
            cuda::ptx::space_shared, &full[queue_position], tx_bytes);

        const int32_t coords_a[2] = {k_tile * BK, static_cast<int>(blockIdx.y) * BM};
        const int32_t coords_b[2] = {k_tile * BK, static_cast<int>(blockIdx.x) * BN};

        cuda::ptx::cp_async_bulk_tensor(
            cuda::ptx::space_cluster, cuda::ptx::space_global, tile_a, &AMap,
            coords_a, &full[queue_position]);
        cuda::ptx::cp_async_bulk_tensor(
            cuda::ptx::space_cluster, cuda::ptx::space_global, tile_b, &BMap,
            coords_b, &full[queue_position]);
      }
    }
  } else {
    // consumer warp group
    // responsible for computing a single 128 x 128 output tile
    // it does the computation in phases, by loading BM x BK for A
    // and BK x BN for B, which amounts to 128 x 64 each
    // 4096 / 64 = 64 phases
    
    // compute the number of blocks in the K dimension
    // this determines the number of phases per output tile
    int no_blocks_k_dim = (K + BK - 1) / BK;

    for (int phase = 0; phase < no_blocks_k_dim; phase++){
      // ensure there is data in the queue to consume
      int queue_position = phase % QSIZE;

      // Wait for both TMA loads to complete this slot's full phase.
      const uint32_t full_phase = (phase / QSIZE) & 1;
      wait_for_phase(&full[queue_position], full_phase);

      // determine the base address of the current slot
      auto* tile_a = &sA[queue_position * BM * BK];
      auto* tile_b = &sB[queue_position * BN * BK];

      // perform the WGMMA computation
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");

      // determine the number of WGMMA computations for this phase
      int no_wgmma_tiles = (BK + WGMMA_K - 1) / WGMMA_K;

      // the output tile is 128 x 128
      // but the wgmma instruction we use is m64n128k16
      // which computes a 64 x 128 output
      // this means we also need to iterate over the M dimension
      #pragma unroll
      for (int m_tile = 0; m_tile < BM / WGMMA_M; m_tile++){
        // for each M tile we perform the wgmma computation
        for (int offset = 0; offset < no_wgmma_tiles; offset++){
          uint64_t desc_a = shared_mem_descriptor(
              &tile_a[m_tile * WGMMA_M * BK + offset * WGMMA_K], BK);
          uint64_t desc_b = shared_mem_descriptor(
              &tile_b[offset * WGMMA_K], BK);
          wgmma128(acc[m_tile], desc_a, desc_b);
        }
      }

      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      
      // Signal that the slot is empty after WGMMA is done reading it.
      if (threadIdx.x == 0) {
        cuda::ptx::mbarrier_arrive(&empty[queue_position]);
      }
    }

    // write the accumulator values to global memory
    const int tid = threadIdx.x;
    const int warp_id = tid / 32;
    const int lane_id = tid % 32;

    #pragma unroll
    for (int m_tile = 0; m_tile < BM / WGMMA_M; m_tile++) {
      #pragma unroll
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
  constexpr size_t DYNAMIC_SMEM_BYTES = sizeof(SharedTiles);

  CHECK_ERR(cudaFuncSetAttribute(
      kernel4, cudaFuncAttributeMaxDynamicSharedMemorySize,
      static_cast<int>(DYNAMIC_SMEM_BYTES)));

  // grid dimension
  const int m_tiles = (M + BM - 1) / BM;
  const int n_tiles = (N + BN - 1) / BN;

  // launch the kernel
  const dim3 grid(n_tiles, m_tiles);
  kernel4<<<grid, THREADS_PER_BLOCK, DYNAMIC_SMEM_BYTES>>>(
      M, N, K, AMap, BMap, C);
  CHECK_ERR(cudaGetLastError());
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel4);
  return run_benchmark(launch_kernel4);
}
