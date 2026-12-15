#include "../common.cuh"

// this follows exactly the same format that kernel2 follows
// I'd outline the steps and then see what can be extracted into a generic / common file
//
// steps:
// define the shared mem space for A and B
// define the accumulator
// setup barriers
// loop over work tma block sizes for each warpgroup
// perform the tma load (requires tensor map)
// perform wgmma computation (required shared mem descriptor)
// write the accumulator values to shared memory
//
// so I can move the tensor map creeator to a folder itself
// then the wgmma functions to one
// and the shared memory descriptor function to one
// it also feels like I should be able to make the epilogue more descriptive


static void launch_kernel3(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  // TODO: Implement the kernel and launch it here.
}

int main(void) {
  // Run a correctness check against cuBLAS.
  run_correctness(launch_cublas, launch_kernel3);
  // Run the benchmark on the target GPU.
  return run_benchmark(launch_kernel3);
}
