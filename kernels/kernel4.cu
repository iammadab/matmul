#include "../common.cuh"

// okay I need to understand the main idea behind this kernel
// there is this big issue where we perform one tma load, then we compute and then repeat
// but we could overlap them
// I believe this kernel is trying to target that exact problem
// thinking about it, how do we solve this problem
// we are limited by the buffer size, we load (that takes up shared memory)
// and then we compute (this frees up shared memory)
// for something like this, it is important to know the relative speed on
// loading from mmemory and computing
// to be compute bound you want the latter to take longer, but I don't think
// that might be possible. 
//
// it feels like he is missing an opportunity to do vectorized loads
// the idea is to have some shared queue, then have a consumer and a producer
// have the producer write to the queue, then the consumer reads from it. 
// there needs to be some synchronization to get both of them to work together.
//
// so I need to determine my desired launch configuration
// then determine the synchronization approach
// that should mostly be enough to do this
//
// launch configurations
// given that we really only need on thread to trigger a TMA
// it feels weird that we need two warp groups, I'd try to get away with a single warp
// and then 4 more for the consumer 
// so 5 warps in total as opposed to 8 (per block I guess)

static void launch_kernel4(int M, int N, int K, const half *A, const half *B,
                           half *C) {
  // TODO: Implement kernel4 and launch it here.
}

int main(void) {
  run_correctness(launch_cublas, launch_kernel4);
  return run_benchmark(launch_kernel4);
}
