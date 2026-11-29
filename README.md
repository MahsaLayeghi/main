# Real CPU vs GPU Benchmark on a Small MLP

Measure the wall-clock cost of a forward pass on both CPU and a real NVIDIA T4 GPU, across three batch sizes.

## Layout

```
model.py       given — the fixed BenchMLP architecture
benchmark.py   YOU fill in bench_cpu() and bench_cuda()
tests/         given
```

## Quickstart

```bash
./run.sh              # runs benchmark.py, saves results.json
./test.sh             # pytest
nvidia-smi            # confirm the T4 is attached
cat results.json | python -m json.tool
```

## The classic GPU-timing gotcha

CPU code is synchronous: `time.perf_counter()` before and after `model(x)` measures the real work.

GPU code is **asynchronous**: `model(x)` on CUDA returns almost instantly (it just queues the kernel launch). Timing it that way makes the GPU look impossibly fast — you're timing the launch, not the execution. **You must call `torch.cuda.synchronize()`** before starting the timer AND before stopping it. Every serious PyTorch benchmark you'll ever read does this.

## Analysis (150–250 words)

> Replace this section with your analysis. Include:
> 1. Your actual CPU vs GPU numbers at batch=16 vs batch=256.
> 2. Was the GPU faster at every batch size? How much did latency grow from 16 to 256 on each device, compared with throughput? Why?
> 3. Why is `torch.cuda.synchronize()` required for correct GPU timing?
> 4. Which NVIDIA library does the GPU work for these Linear layers (cuDNN or cuBLAS), and when would cuDNN matter more?
