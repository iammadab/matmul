#include "../common.cuh"
#include "shared_utils.cuh"
#include "wgmma.cuh"

#include <assert.h>
#include <cuda.h>
#include <cuda/ptx>

// WGMMA tile dimensions
constexpr int WGMMA_M = 64;
constexpr int WGMMA_N = 256;
constexpr int WGMMA_K = 16;

// TMA tile dimensions
constexpr int BM = 128;
constexpr int BN = 256;
constexpr int BK = 64;

// size of the shared queue for the producer and consumer
constexpr int QSIZE = 3;

static __device__ __forceinline__ void wait_for_phase(uint64_t* mbarrier, uint32_t phase) {
  while (!cuda::ptx::mbarrier_try_wait_parity(mbarrier, phase)) {}
}

static __device__ __forceinline__ void advance_queue(int& slot, uint32_t& parity) {
  if (++slot == QSIZE) {
    slot = 0;
    parity ^= 1;
  }
}

// keep all TMA destinations at the origin of the 128B swizzle patternnn
constexpr int SWIZZLE_ALIGNMENT = 1024;
static_assert((BM * BK * sizeof(half)) % SWIZZLE_ALIGNMENT == 0);
static_assert((BK * BN * sizeof(half)) % SWIZZLE_ALIGNMENT == 0);

struct SharedTiles {
  alignas(SWIZZLE_ALIGNMENT) half A[BM * BK * QSIZE];
  alignas(SWIZZLE_ALIGNMENT) half B[BK * BN * QSIZE];
};

// responsible for scheduling closeby blocks 
// for all active CTAs so that we have better L2 hit rate
constexpr int CLUSTER_CTAS = 2;

static __device__ __forceinline__ bool schedule_tile(
    int cluster_id, int rank, int iteration, int m_tiles, int n_tiles,
    int& tile_m, int& tile_n) {
  constexpr int GROUP_M = 16;
  constexpr int GROUP_N_PAIRS = 8 / CLUSTER_CTAS;
  constexpr int GROUP_SIZE = GROUP_M * GROUP_N_PAIRS;

  // Schedule horizontal pairs first; the rank picks a column within the pair.
  const int n_pairs = n_tiles / CLUSTER_CTAS;
  const int index = iteration * (gridDim.x / CLUSTER_CTAS) + cluster_id;
  if (index >= m_tiles * n_pairs) return false;

  // Complete groups need only one division by a runtime value.
  if (m_tiles % GROUP_M == 0 && n_pairs % GROUP_N_PAIRS == 0) {
    const int group = index / GROUP_SIZE;
    const int groups_n = n_pairs / GROUP_N_PAIRS;
    const int local = index % GROUP_SIZE;
    tile_m = (group / groups_n) * GROUP_M + local / GROUP_N_PAIRS;
    const int pair_n = (group % groups_n) * GROUP_N_PAIRS + local % GROUP_N_PAIRS;
    tile_n = pair_n * CLUSTER_CTAS + rank;
    return true;
  }

  // Pack partial groups at the bottom and right without padding the schedule.
  const int band_size = GROUP_M * n_pairs;
  const int first_m = (index / band_size) * GROUP_M;
  const int rows = min(GROUP_M, m_tiles - first_m);
  const int in_band = index % band_size;
  const int group_size = rows * GROUP_N_PAIRS;
  const int first_pair = (in_band / group_size) * GROUP_N_PAIRS;
  const int cols = min(GROUP_N_PAIRS, n_pairs - first_pair);
  const int local = in_band % group_size;
  tile_m = first_m + local / cols;
  tile_n = (first_pair + local % cols) * CLUSTER_CTAS + rank;
  return true;
}

__global__ __launch_bounds__(288, 1)
void __cluster_dims__(CLUSTER_CTAS, 1, 1)
kernel9(int M, int N, int K, const __grid_constant__ CUtensorMap AMap, const __grid_constant__ CUtensorMap BMap, half *C, int m_tiles, int n_tiles) {
  // this kernel implements persistent kernels
  // so we launch the kernel once and that kernel is
  // responsible for multiple tiles.
  // with this setup we can hide the load operation 
  // behind the store operation.
  
  // the layout is as follows
  // consumer 1 = thread 0 - 127
  // consumer 2 = thread 128 - 255
  // producer   = thread 256 - 287
  const int cluster_id = blockIdx.x / CLUSTER_CTAS;
  const int cluster_rank = blockIdx.x % CLUSTER_CTAS;

  // Dynamic shared storage for the A and B tile queues
  extern __shared__ __align__(SWIZZLE_ALIGNMENT) unsigned char dynamic_smem[];
  auto* shared_tiles = reinterpret_cast<SharedTiles*>(dynamic_smem);
  half* sA = shared_tiles->A;
  half* sB = shared_tiles->B;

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
      // Complete the initial empty phase so the first producer wait succeeds.
      cuda::ptx::mbarrier_arrive(&empty[i]);
      cuda::ptx::mbarrier_arrive(&empty[i]);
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
      int queue_position = 0;
      uint32_t parity = 0;

      // iterate over multiple output tiles
      int tile_m, tile_n;
      for (int iteration = 0;
           schedule_tile(cluster_id, cluster_rank, iteration, m_tiles, n_tiles, tile_m, tile_n);
           ++iteration) {
        for (int k_tile = 0; k_tile < no_blocks_k_dim; k_tile++) {
          wait_for_phase(&empty[queue_position], parity);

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
          advance_queue(queue_position, parity);
        }
      }
    }
  } else {
    // consumer warp gropus (threads 0 - 255)
    const int consumer_id = threadIdx.x / 128;
    // Each warpgroup computes 64 rows across all 256 columns.
    const int consumer_row = consumer_id * WGMMA_M;
    const int consumer_thread = threadIdx.x % 128;
    const int no_blocks_k_dim = (K + BK - 1) / BK;
    int queue_position = 0;
    uint32_t parity = 0;

    // iterate over multiple output files
    int tile_m, tile_n;
    for (int iteration = 0;
         schedule_tile(cluster_id, cluster_rank, iteration, m_tiles, n_tiles, tile_m, tile_n);
         ++iteration) {
      float acc[WGMMA_N / 2] = {};

      for (int k_tile = 0; k_tile < no_blocks_k_dim; k_tile++) {
        // wait for both TMA loads to complete this slot's full phase
        wait_for_phase(&full[queue_position], parity);

        // determine the base address of the current slot
        // for the a tile and the b tile
        half* tile_a = &sA[queue_position * BM * BK + consumer_row * BK];
        half* tile_b = &sB[queue_position * BN * BK];

        // perform the WGMMA computation
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
        // determine the number of WGMMA computations for this phase
        int no_wgmma_tiles = (BK + WGMMA_K - 1) / WGMMA_K;

        #pragma unroll
        for (int k_offset = 0; k_offset < no_wgmma_tiles; ++k_offset) {
          uint64_t desc_a = shared_mem_descriptor(&tile_a[k_offset * WGMMA_K], BK);
          uint64_t desc_b = shared_mem_descriptor(&tile_b[k_offset * WGMMA_K], BK);
          wgmma256(acc, desc_a, desc_b);
        }

        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");

        // signal this queue slot empty only after both consumer warpgropus have finished
        // using its A and B tiles
        if (consumer_thread == 0) {
            cuda::ptx::mbarrier_arrive(&empty[queue_position]);
        }
        advance_queue(queue_position, parity);
      }

      // epilogue
      const int warp_id = consumer_thread / 32;
      const int lane_id = consumer_thread % 32;

      // C is column-major. Each group of eight registers spans two rows
      // and two pairs of columns in the WGMMA accumulator layout.
      const int row = tile_m * BM + consumer_row + 16 * warp_id + lane_id / 4;
      #pragma unroll
      for (int i = 0; i < WGMMA_N / 16; ++i) {
        const int col = tile_n * BN + 16 * i + 2 * (lane_id % 4);
        const float* d = &acc[8 * i];
        half* dst = C + col * M + row;
        dst[0] = __float2half_rn(d[0]);
        dst[M] = __float2half_rn(d[1]);
        dst[8] = __float2half_rn(d[2]);
        dst[M + 8] = __float2half_rn(d[3]);
        dst[8 * M] = __float2half_rn(d[4]);
        dst[9 * M] = __float2half_rn(d[5]);
        dst[8 * M + 8] = __float2half_rn(d[6]);
        dst[9 * M + 8] = __float2half_rn(d[7]);
      }
    }
  }
}

static void launch_kernel9(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  assert(M % BM == 0);
  assert(N % (CLUSTER_CTAS * BN) == 0);
  assert(K % BK == 0);

  // create tensor map A
  CUtensorMap AMap = make_tmap(A, M, K, BM, BK);
  // create tensor map B
  CUtensorMap BMap = make_tmap(B, N, K, BN, BK);

  // launch configuration
  
  // still has two consumers and 1 producer warp
  constexpr int THREADS_PER_BLOCK = 288;
  constexpr size_t DYNAMIC_SMEM_BYTES = sizeof(SharedTiles);

  CHECK_ERR(cudaFuncSetAttribute(kernel9, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(DYNAMIC_SMEM_BYTES)));
  
  // since we are launching persistent kernels, then this should be equal to the number of SMs
  int device, sm_count;
  CHECK_ERR(cudaGetDevice(&device));
  CHECK_ERR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));

  // grid dimension
  const int m_tiles = M / BM;
  const int n_tiles = N / BN;
  const int tile_count = m_tiles * n_tiles;

  // launch the kernel
  // Cap the grid at one 16 x 8 tile group per scheduling round.
  constexpr int MAX_CTAS = 128;
  int grid = sm_count > tile_count ? tile_count : sm_count;
  if (grid > MAX_CTAS) grid = MAX_CTAS;
  grid -= grid % CLUSTER_CTAS;
  kernel9<<<grid, THREADS_PER_BLOCK, DYNAMIC_SMEM_BYTES>>>(M, N, K, AMap, BMap, C, m_tiles, n_tiles);
  CHECK_ERR(cudaGetLastError());
}

static void launch_cublas_column_major(int M, int N, int K, const half *A, const half *B, half *C) {
  // Row-major C^T has the same memory layout as column-major C.
  launch_cublas(N, M, K, B, A, C);
}

int main(void) {
  run_correctness(launch_cublas_column_major, launch_kernel9);
  return run_benchmark(launch_kernel9);
}
