# FP16 matmul on H100

A CUDA matmul worklog, from a first Tensor Core kernel at **298 TFLOP/s** to async TMA stores at **760 TFLOP/s** on a 4096 × 4096 × 4096 workload.

## Run on Modal

From the repository root, install the Modal CLI and authenticate:

```sh
python -m pip install modal
modal setup
```

```sh
modal run modal_run.py benchmark cublas
modal run modal_run.py benchmark kernel9
```

The targets covered here are `cublas` and `kernel2` through `kernel9`. Modal builds with CUDA 12.8.1 and runs on an H100. Custom kernels compare their output against cuBLAS before timing. Each benchmark averages 10 launches after 3 warmups and saves a timestamped result in `benchmarks/`.

To profile a target with Nsight Compute, install `ncu-ui` locally and add it to your `PATH`. The runner captures a report on Modal, saves it in `benchmarks/`, and opens it locally:

```sh
modal run modal_run.py profile kernel9
```

## Worklog

Throughput and percentages below come from the linked PR milestones unless noted. The cuBLAS baseline varied between runs.

### Kernel 2: Tensor core matmul via TMA ([PR #1](https://github.com/iammadab/matmul/pull/1))

This is the first kernel implementation. CUBLAS on the H100 achieves 760.83 TFLOP/s. This kernel achieves 297.79 TFLOP/s, approximately 39% of CUBLAS.

The kernel assigns one warp group (4 warps, 128 threads) to a single 64 x 64 output tile. The TMA loads the input tiles needed to compute that output tile in 64 x 64 tile sizes, and performs 4 `m64n64k16` WGMMA instructions per input tile loaded, with a final store epilogue.

### Kernel 3: Increasing tile sizes ([PR #2](https://github.com/iammadab/matmul/pull/2))

This PR makes a couple changes.

First I moved to a k-major layout, where the k dimension is the contiguous dimension for both A and B, as opposed to the MN major layout I was using before. Now cublas runs at 749 TFLOP/s and kernel2 runs at 282 TFLOP/s (37% of CUBLAS).

Then for kernel3, I increased the tile size computed per warp group to 128 x 128, previously this was set to 64 x 64. Kernel3 runs at 349 TFLOP/s (46.5% of CUBLAS).

### Kernel 4: Producer + consumer to hide load latency ([PR #3](https://github.com/iammadab/matmul/pull/3))

Overlapping TMA loads with computation now, found queue size = 2 to have the best performance.

Kernel4 is now at 498 TFLOP/s (66.5% of CUBLAS), the biggest improvement was actually adding `#pragma unroll`.

### Kernel 5: 128 x 256 tiles using two consumers ([PR #4](https://github.com/iammadab/matmul/pull/4))

Increases the output tile size computed by a single thread block from 128 x 128 to 128 x 256. The main thing we are taking advantage of is the fact that both use the same A tile, so we can take advantage of that data reuse, increasing our arithmetic intensity. This kernel achieved ~551 TFLOP/s which is ~74% of CUBLAS.

I identified that the epilogue is wasting a lot of FLOPs so I'd address that in the next PR.

### Kernel 6: Improved epilogue ([PR #5](https://github.com/iammadab/matmul/pull/5))

There is a structure in the epilogue where threads can pack two register writes into a single one. Doing this packing and also avoiding bound checks on every block lead to ~649 TFLOP/s (85% of CUBLAS).

There is still a lot of optimization on the epilogue side.

### Kernel 7: Persistent kernels ([PR #6](https://github.com/iammadab/matmul/pull/6))

Rather than launching a different thread block for each output tile, this PR makes one thread block responsible for multiple output tiles. The advantage of this is that we can overlap the store of an output tile with the load of the next output tile (reducing the critical path).

To do this effectively we needed a custom schedule that allows higher L2 hit rate for the active thread blocks. I also added some improvement to the phase calculation, reducing instruction issue. Kernel7 reached 90.45% of CUBLAS.

### Kernel 8: Column-major epilogue + switch to wgmma256 ([PR #7](https://github.com/iammadab/matmul/pull/7))

This has two optimizations.

Epilogue: writing C as column major, this allows us to have more coalesced stores.

WGMMA: previously I was doing wgmma128, switch to wgmma256, so computing in 64 x 256 blocks instead.

The two optimizations combined takes us to ~719 TFLOP/s (~96% of CUBLAS).

### Kernel 9: Async stores ([PR #9](https://github.com/iammadab/matmul/pull/9))

At this point, the consumers were still writing the output directly to global memory. I was already overlapping loads with compute, so the next question was whether I could get the stores out of the way too.

Each consumer writes its part of C to shared memory, then kicks off a TMA store. The store can run while the consumer starts computing the next tile. This took kernel9 to about 760 TFLOP/s, which is where I stopped.

### Where I stopped

Async stores were the last optimization kept. Write-through stores and skipping the explicit accumulator reset were slower in separate tests. The measured gain from Hilbert tile scheduling was within run-to-run variation, so I reverted it.

### Final comparison

Across three Modal H100 runs per target at 4096 × 4096 × 4096, kernel9's median was **759.86 TFLOP/s (0.180874 ms)** versus **750.19 TFLOP/s (0.183206 ms)** for cuBLAS. That's a **1.3% lead at the median** for this shape. The fastest cuBLAS run reached 770.33 TFLOP/s, so kernel9 did not win every run.

Inspired by Pranjal Shankhdhar's [Outperforming cuBLAS on H100: a Worklog](https://cudaforfun.substack.com/p/outperforming-cublas-on-h100-a-worklog).
