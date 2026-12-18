#include "../common.cuh"

// the idea behind this kernel
// is to have each SM already know what output tiles they'd be using 
// that way we can hide the store behind the next tile load
// because right now we have to do the store non-overlapped
// and then load the next tile on that sm
//
// now we just launch a fixed number of kernels
// and try to overlap the load and the store latency
//
// what is the approach to doing it? the latency hiding.
// we do the load with the tma load, how do we then do the store at the same time?
// we can do the next load immediately after the wgmma computations are done
// at that point it is safe to do the async load, put a barrier 
// and then wait 
//
// but actually we don't care about this because we have a producer
// the producer should just keep loading until done
// so really all we need to do is have a proper loop for the producer 
// such that once something is ready he works on it
// so it needs a way to know how many kernels it has and when its work is done
//
// launch configurations is where it is at.

__global__ void kernel7(int M, int N, int K, const __grid_constant__ CUtensorMap AMap, const __grid_constant__ CUtensorMap BMap, half *C) {

}

static void launch_kernel7(int M, int N, int K, const half *A, const half *B,
                           half *C) {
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
  const int m_tiles = (M + BM - 1) / BM;
  const int n_tiles = (N + BN - 1) / BN;
  const int tile_count = m_tiles * n_tiles;

  // launch the kernel
  // grid size is max sm_count
  int grid = sm_count > tile_count ? tile_count : sm_count;
  kernel7<<<grid, THREADS_PER_BLOCK, DYNAMIC_SMEM_BYTES>>>(M, N, K, AMap, BMap, C);
  CHECK_ERR(cudaGetLastError());
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel7);
  return run_benchmark(launch_kernel7);
}
