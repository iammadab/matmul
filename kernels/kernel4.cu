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

  // init synchronization barriers
  // the producer waits on empty and arrives on full
  // the consumer waits on full and arrives on empty
  // also arrives on all empty barriers, as the initial state of the buffer is empty
  __shared__ barrier full[QSIZE], empty[QSIZE]
  if (threadIdx.x == 0) {
    for (int i = 0; i < QSIZE; i++) {
      init(&full[i], 1);
      init(&empty[i], 1);

      // signal that all buffers are empty
      // so the producer can begin work immediately
      empty[i].arrive()
    }
    cde::fence_proxy_sync_shared_cta();
  }
  __syncthreads();

  // initialize the result accumulator for each thread
  float acc[BM / WGMMA_M][WGMMA_N / 2] = {};

  if threadIdx.x > 127 {
    // producer warp
    if threadIx.x % 32 == 0 {
      // elected producer thread in the producer warp
    }

  } else {
    // consumer warp group
    // responsible for computing a single 128 x 128 output tile
    // it does the computation in phases, by loading BM x BK for A
    // and BK x BN for B, which amounts to 128 x 64 each
    // 4096 / 64 = 64 phases
    
    // set all buffer slots to empty at the start
    // so the consumer can start populating it
    for (int i = 0; i < QSIZE; i++) {
      empty[i].arrive();
    }

    // compute the number of blocks in the K dimension
    // this determines the number of phases per output tile
    int no_blocks_k_dim = (K + BK - 1) / BK;

    // no of blocks in the M and N dimension
    const int tile_m = blockIdx.y;
    const int tile_n = blockIdx.x;

    for (int phase = 0; phase < no_blocks_k_dim; phase++){
      // ensure there is data in the queue to consume
      int queue_position = phase % QSIZE;

      // perform the WGMMA computation
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");

      // determine the number of WGMMA computations for this phase
      int no_wgmma_tiles = (BK + WGMMA_K - 1) / WGMMA_K;

      // the output tile is 128 x 128
      // but the wgmma instruction we use is m64n128k16
      // which computes a 64 x 128 output
      // this means we also need to iterate over the M dimension
      for (int m_tile = 0; m_tile < BM / WGMMA_M; m_tile++){
        // for each M tile we perform the wgmma computation
        for (int offset = 0; offset < no_wgmma_tiles; offset++){
          // TODO: we need to know what portion of the queue we are in so we can build the correct shared memory descriptor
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
