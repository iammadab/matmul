#include "../common.cuh"
#include "shared_utils.cuh"

#include <assert.h>

// TMA tile dimensions
constexpr int BM = 128;
constexpr int BN = 256;
constexpr int BK = 64;

// size of the shared queue for the producer and consumer
constexpr int QSIZE = 3;

// keep all TMA destinations at the origin of the 128B swizzle patternnn
constexpr int SWIZZLE_ALIGNMENT = 1024;
static_assert((BM * BK * sizeof(half)) % SWIZZLE_ALIGNMENT == 0);
static_assert((BK * BN * sizeof(half)) % SWIZZLE_ALIGNMENT == 0);

struct SharedTiles {
  alignas(SWIZZLE_ALIGNMENT) half A[BM * BK * QSIZE];
  alignas(SWIZZLE_ALIGNMENT) half B[BK * BN * QSIZE];
};

__global__ void kernel7(int M, int N, int K, const __grid_constant__ CUtensorMap AMap, const __grid_constant__ CUtensorMap BMap, half *C, int tile_count, int m_tiles, int n_tiles) {
  // this kernel implements persistent kernels
  // so we launch the kernel once and that kernel is
  // responsible for multiple tiles.
  // with this setup we can hide the load operation 
  // behind the store operation.
  
  // the layout is as follows
  // consumer 1 = thread 0 - 127
  // consumer 2 = thread 128 - 255
  // producer   = thread 256 - 287

  // Dynamic shared storage for the A and B tile queues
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
      // both consumer warpgroups must finish before the producer reuses a slot
      cuda::ptx::mbarrier_init(&empty[i], 2);
    }
    cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
  }
  __syncthreads();

  if (threadIdx.x > 255) {
    // producer warp: thread 256 is the sole producer representative
    if (threadIdx.x == 256) {
      // producer logic
      const int no_blocks_k_dim = (K + BK - 1) / BK;
      constexpr uint32_t BYTES_A = BM * BK * sizeof(half);
      constexpr uint32_t BYTES_B = BK * BN * sizeof(half);

      // iterate over multiple output tiles
      for (int output_tile = blockIdx.x; output_tile < tile_count; output_tile += gridDim.x) {
        for (int k_tile = 0; k_tile < no_blocks_k_dim; k_tile++) {
          // to compute the correct queue position and slot phase
          // we need to know how many sub tiles (i.e. tiles occupying one slot) we have seen
          // so we can compute the exact queue position and phase
          int nth_output_tile = output_tile / gridDim.x;
          int no_sub_tiles_seen = nth_output_tile * no_blocks_k_dim + k_tile;

          const int queue_position = no_sub_tiles_seen % QSIZE;
          const uint32_t generation = no_sub_tiles_seen / QSIZE;

          const int tile_m = output_tile / n_tiles;
          const int tile_n = output_tile % n_tiles;

          // each slot starts empty, only block on barrier after looping
          if (generation > 0) {
            const uint32_t empty_phase = (generation - 1) & 1;
            wait_for_phase(&empty[queue_position], empty_phase);
          }

          half* tile_a = &sA[queue_position * BM * BK];
          half* tile_b = &sB[queue_position * BK * BN];
          const uint32_t tx_bytes = BYTES_A + BYTES_B;

          // add byte arrival requirements
          cuda::ptx::mbarrier_arrive_expect_tx(
              cuda::ptx::sem_release, cuda::ptx::scope_cta,
              cuda::ptx::space_shared, &full[queue_position], tx_bytes);

          const int32_t coords_a[2] = {k_tile * BK, tile_m * BM};
          const int32_t coords_b[2] = {k_tile * BK, tile_n * BN};

          // async load A tile
          cuda::ptx::cp_async_bulk_tensor(
              cuda::ptx::space_cluster, cuda::ptx::space_global, tile_a, &AMap,
              coords_a, &full[queue_position]);
          
          // async load B tile
          cuda::ptx::cp_async_bulk_tensor(
              cuda::ptx::space_cluster, cuda::ptx::space_global, tile_b, &BMap,
              coords_b, &full[queue_position]);
        }
      }

    }
  } else {
    // consumer logic
  }
}

static void launch_kernel7(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  assert(M % BM == 0);
  assert(N % BN == 0);
  assert(K % BK == 0);

  // create tensor map A
  CUtensorMap AMap = make_tmap(A, M, K, BM, BK);
  // create tensor map B
  CUtensorMap BMap = make_tmap(B, N, K, BN, BK);

  // launch configuration
  
  // still has two consumers and 1 producer warp
  constexpr int THREADS_PER_BLOCK = 288;
  constexpr size_t DYNAMIC_SMEM_BYTES = sizeof(SharedTiles);

  CHECK_ERR(cudaFuncSetAttribute(kernel7, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(DYNAMIC_SMEM_BYTES)));
  
  // since we are launching persistent kernels, then this should be equal to the number of SMs
  int device, sm_count;
  CHECK_ERR(cudaGetDevice(&device));
  CHECK_ERR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));

  // grid dimension
  const int m_tiles = M / BM;
  const int n_tiles = N / BN;
  const int tile_count = m_tiles * n_tiles;

  // launch the kernel
  // grid size is max sm_count
  int grid = sm_count > tile_count ? tile_count : sm_count;
  kernel7<<<grid, THREADS_PER_BLOCK, DYNAMIC_SMEM_BYTES>>>(M, N, K, AMap, BMap, C, tile_count, m_tiles, n_tiles);
  CHECK_ERR(cudaGetLastError());
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel7);
  return run_benchmark(launch_kernel7);
}
