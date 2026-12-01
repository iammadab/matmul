#include "../common.cuh"

// TODO: Implement Kernel 2: tensor-core matmul using TMA and an epilogue.
// The host launcher should prepare any required tensor maps/resources and
// launch the kernel for the requested matrix dimensions.
static void launch_kernel2(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  // create tensor map for A and B
  // the pass this to the actual kernel
  // what else does the actual kernel need?
  // needs pointers to A, B and C (c for the epilogue)
}

int main(void) {
  // run a correctness check against cublas
  run_correctness(launch_cublas, launch_kernel2);
  // run the benchmark on the target GPU
  return run_benchmark(launch_kernel2);
}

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
