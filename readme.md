# FP16 matmul on H100

A CUDA matmul worklog, from a first Tensor Core kernel at **298 TFLOP/s** to async TMA stores at **760 TFLOP/s** on a 4096 × 4096 × 4096 workload.

## Run on Modal

From the repo root:

```sh
# Benchmark kernel9 (async TMA stores)
modal run modal_run.py benchmark kernel9

# Benchmark cuBLAS
modal run modal_run.py benchmark cublas

# Profile kernel9 with Nsight Compute
modal run modal_run.py profile kernel9
```

Use `cublas` or any kernel from `kernel2` through `kernel9`. Results go in `benchmarks/`.

Profiling needs `ncu-ui` on your local `PATH` to open the report.

## Worklog

The percentages in the headings are relative to cuBLAS. The baseline varied between runs.

### Kernel 2: First Tensor Core kernel (39%)

This is the first kernel implementation. cuBLAS on the H100 achieves 760.83 TFLOP/s. This kernel achieves 297.79 TFLOP/s ([PR #1](https://github.com/iammadab/matmul/pull/1)).

The kernel assigns one warp group (4 warps, 128 threads) to a single 64 x 64 output tile. The TMA loads the input tiles needed to compute that output tile in 64 x 64 tile sizes, and performs 4 `m64n64k16` WGMMA instructions per input tile loaded, with a final store epilogue.

### Kernel 3: Larger tiles (46.5%)

First I moved to a k-major layout, where the k dimension is the contiguous dimension for both A and B, as opposed to the MN major layout I was using before. Now cublas runs at 749 TFLOP/s and kernel2 runs at 282 TFLOP/s (37% of CUBLAS).

Then for kernel3, I increased the tile size computed per warp group to 128 x 128, previously this was set to 64 x 64. Kernel3 runs at 349 TFLOP/s ([PR #2](https://github.com/iammadab/matmul/pull/2)).

### Kernel 4: Overlapping loads and compute (66.5%)

Overlapping TMA loads with computation now, found queue size = 2 to have the best performance.

Kernel4 is now at 498 TFLOP/s ([PR #3](https://github.com/iammadab/matmul/pull/3)). The biggest improvement was actually adding `#pragma unroll`.

### Kernel 5: Two consumers (74%)

Increases the output tile size computed by a single thread block from 128 x 128 to 128 x 256. The main thing we are taking advantage of is that both consumers use the same A tile, increasing our arithmetic intensity. This kernel achieved ~551 TFLOP/s ([PR #4](https://github.com/iammadab/matmul/pull/4)).

I identified that the epilogue is wasting a lot of FLOPs so I'd address that in the next PR.

### Kernel 6: Packed output stores (85%)

There is a structure in the epilogue where threads can pack two register writes into a single one. Doing this packing and also avoiding bound checks on every block led to ~649 TFLOP/s ([PR #5](https://github.com/iammadab/matmul/pull/5)).

There is still a lot of optimization on the epilogue side.

### Kernel 7: Persistent blocks (90.45%)

Rather than launching a different thread block for each output tile, this PR makes one thread block responsible for multiple output tiles. The advantage of this is that we can overlap the store of an output tile with the load of the next output tile (reducing the critical path).

To do this effectively we needed a custom schedule that allows higher L2 hit rate for the active thread blocks. I also added some improvement to the phase calculation, reducing instruction issue ([PR #6](https://github.com/iammadab/matmul/pull/6)).

### Kernel 8: Column-major output + wider WGMMA (96%)

Epilogue: writing C as column major, this allows us to have more coalesced stores.

WGMMA: previously I was doing wgmma128, switch to wgmma256, so computing in 64 x 256 blocks instead.

The two optimizations combined take us to ~719 TFLOP/s ([PR #7](https://github.com/iammadab/matmul/pull/7)).

### Kernel 9: Async TMA stores (101%)

At this point, the consumers were still writing the output directly to global memory. I was already overlapping loads with compute, so the next question was whether I could get the stores out of the way too.

Each consumer writes its part of C to shared memory, then kicks off a TMA store. The store can run while the consumer starts computing the next tile. This took kernel9 to about 760 TFLOP/s, which is where I stopped ([PR #9](https://github.com/iammadab/matmul/pull/9)).

### Where I stopped

Async stores were the last optimization kept. Write-through stores and skipping the explicit accumulator reset were slower in separate tests. The measured gain from Hilbert tile scheduling was within run-to-run variation, so I reverted it.

### Final comparison

Across three Modal H100 runs per target at 4096 × 4096 × 4096, kernel9's median was **759.86 TFLOP/s (0.180874 ms)** versus **750.19 TFLOP/s (0.183206 ms)** for cuBLAS. That's a **1.3% lead at the median** for this shape. The fastest cuBLAS run reached 770.33 TFLOP/s, so kernel9 did not win every run.

Inspired by Pranjal Shankhdhar's [Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog).
