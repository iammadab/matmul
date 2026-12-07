#include "../common.cuh"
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

__device__ uint64_t shared_mem_descriptor(half* ptr) {
  // convert the generic cuda point to its shared memory address representation
  // omit the low 4 bits
  uint32_t addr_offset = __cvta_generic_to_shared(ptr) >> 4; 

  uint64_t descriptor = 0;
  descriptor |= addr_offset & 0x3fff;
  descriptor |= (uint32_t)16 << 16;
  descriptor |= (uint64_t)1024 << 32;
  descriptor |= 1llu << 62;

  return descriptor;
}

__device__ __forceinline__ void wgmma(float (&d)[32], uint64_t desc_a,
                                      uint64_t desc_b) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, "
      "%8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, "
      "%24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, 1, 1, 1, 0, 0;"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
        "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
        "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
        "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b)
  );
}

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
          sB, &BMap, tile_n * BN, phase * BK, loadB);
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
      uint64_t desc_a = shared_mem_descriptor(&sA[offset * WGMMA_K]);
      uint64_t desc_b = shared_mem_descriptor(&sB[offset * WGMMA_K]);
      wgmma(acc, desc_a, desc_b);
    }
    
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  }

  // write to global memory (think about how to make it coalesced)
  // epilogue

  /*
  *
  * - Implementation Breakdown
    - process
      - we need to move 64 x 64 tiles from global memory to shared memory (swizzled 128B)
        - TMA
          - to do TMA we need the tensorMap for A and B
      - we need to issue 4 wgmma instructions of shape (64 x 16)
        - WGMMA
          - to do this we need the shared_mem_descriptor
    - functions
      - tensor_map creation function
      - shared_mem descriptor function

    - threads perspective
      - one warpgroup takes a 64 x 64 output tile of C
      - in that warp group one thread is responsible for the TMA load (e.g. thread_0, or elect_sync)
      - then all threads in that warp group participate in the wgmma compute
      - when the entire 64x64 output tile is computed, we do the epilogue
  *
  *
  */
}

CUtensorMap make_tmap(const half *addr, cuuint64_t globalM, cuuint64_t globalN, cuuint32_t tileM, cuuint32_t tileN) {
  CUtensorMap TMap{};

  const cuuint64_t globalDim[2] = {globalN, globalM};
  const cuuint64_t globalStrides[1] = {globalN * sizeof(half)};
  const cuuint32_t boxDim[2] = {tileN, tileM};
  const cuuint32_t elementStrides[2] = {1, 1};

  const CUresult tmap_result = cuTensorMapEncodeTiled(
    &TMap,
    CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
    2,
    const_cast<half *>(addr),
    globalDim,
    globalStrides,
    boxDim,
    elementStrides,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    // For FP16, a 64-element contiguous tile row is 128 bytes.
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  );

  if (tmap_result != CUDA_SUCCESS) {
    const char *error_string = nullptr;
    cuGetErrorString(tmap_result, &error_string);
    fprintf(stderr, "cuTensorMapEncodeTiled failed: %s (%d)\n",
            error_string != nullptr ? error_string : "unknown error",
            static_cast<int>(tmap_result));
    exit(EXIT_FAILURE);
  }

  return TMap;
}

static void launch_kernel2(int M, int N, int K, const half *A, const half *B, half *C) {
  // create a tensor map
  CUtensorMap AMap = make_tmap(A, M, K, BM, BK);
  // create b tensor map
  CUtensorMap BMap = make_tmap(B, K, N, BK, BN);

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
