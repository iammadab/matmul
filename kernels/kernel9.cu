#include "../common.cuh"

// so I want to create a thread block cluster of 2
// my grids have been one dimensional
// I am also trying to see how this will fit with the schedule

__global__ __launch_bounds__(288, 1)
void kernel9(int M, int N, int K, const __grid_constant__ CUtensorMap AMap, const __grid_constant__ CUtensorMap BMap, half *C, int tile_count, int m_tiles, int n_tiles) {
  // this is going to be a very tricky kernel
}

static void launch_kernel9(int M, int N, int K, const half *A, const half *B, half *C) {
  assert(M % BM == 0);
  assert(N % BN == 0);
  assert(K % BK == 0);

  // create tensor map A
  CUtensorMap AMap = make_tmap(A, M, K, BM, BK);
  // create tensor map B
  CUtensorMap BMap = make_tmap(B, N, K, BN, BK);

  // launch configuration

  // still has two consumers and 1 producer warp
  constexpr int THREAD_PER_BLOCK = 288;
  constexpr size_t DYNAMIC_SMEM_BYTES  = sizeof(SharedTiles);

  CHECK_ERR(cudaFuncSetAttribute(kernel8, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(DYNAMIC_SMEM_BYTES)));

  int device, sm_count;
  CHECK_ERR(cudaGetDevice(&device));
  CHECK_ERR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));

  // grid dimension
  const int m_tiles = M / BM;
  const int n_tiles = N / BN;
  const int tile_count = m_tiles * n_tiles;

  // launchh the kernel
  constexpr int MAX_CTAS = 128;
  int grid = sm_count > tile_count ? tile_count : sm_count;
  if (grid > MAX_CTAS) grid = MAX_CTAS;
  kernel8<<<grid, THREADS_PER_BLOCK, DYNAMIC_SMEM_BYTES>>>(M, N, K, AMap, BMap, C, tile_count, m_tiles, n_tiles);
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
