"""Benchmark a forward pass on CPU and (if available) CUDA across batch sizes.

Fill in the two TODO functions. main() will call them and write results.json.

Run:  ./run.sh
"""
import json
import time

import torch

from model import BenchMLP


BATCH_SIZES = [16, 64, 256]
N_WARMUP = 3
N_REPEATS = 20


def bench_cpu(model, batch_size, n_warmup, n_repeats):
    """Return the MEAN forward-pass latency in ms across n_repeats runs.

    Steps:
      1. Create x = torch.randn(batch_size, 512)
      2. Do n_warmup untimed forward passes (JIT / cache warmup)
      3. Do n_repeats timed forward passes using time.perf_counter()
      4. Return the mean of the n_repeats timings (in milliseconds)

    Every forward pass must be inside torch.no_grad() (this is inference).
    """
    # TODO: implement
    #raise NotImplementedError("implement bench_cpu()")

    times_ms = []
    x = torch.randn(batch_size, 512)

    with torch.no_grad():
        for _ in range(n_warmup)
            model(x)

        for _ in range(n_repeats)
            start = time.perf_counter()
            model(x)
            end = time.perf_counter()

            times_ms.append((end - start) * 1000)

    return sum(times_ms) / len(times_ms)


@no_grad #this applies to the whole function
def bench_cuda(model, batch_size, n_warmup, n_repeats):
    """Return the MEAN forward-pass latency in ms on CUDA.

    IMPORTANT — GPU timing is different from CPU timing!
    Kernel launches are asynchronous, so a naive time.perf_counter() pair
    around model(x) measures the *launch* time, not the *execution* time.

    You MUST call torch.cuda.synchronize() **before starting** the timer AND
    **before stopping** the timer, on EVERY iteration.

    Assumptions:
      - `model` is ALREADY on the CUDA device
      - Create x = torch.randn(batch_size, 512, device='cuda')
      - Everything runs inside torch.no_grad()
    """
    # TODO: implement
    # raise NotImplementedError("implement bench_cuda()")

    x = torch.randn(batch_size, 512, device = 'cuda')

    for _ in range(n_warmup)
        model(x)

    total_seconds = 0.0
    for _ in range(n_repeats)
        torch.cuda.synchronize()
        start = time.perf_counter()
        model(x)
        torch.cuda.synchronize()
        end = time.perf_counter()
        total_seconds += end - start

    return (total_seconds / n_repeats) * 1000


def throughput_samples_per_second(mean_ms: float, batch_size: int) -> float:
    return batch_size / (mean_ms / 1000.0)


def main():
    torch.manual_seed(0)
    model = BenchMLP().eval()

    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    if cuda_available:
        print(f"Device: {torch.cuda.get_device_name(0)}")

    rows = []
    for bs in BATCH_SIZES:
        cpu_ms = bench_cpu(model, bs, N_WARMUP, N_REPEATS)
        cpu_tp = throughput_samples_per_second(cpu_ms, bs)
        if cuda_available:
            gpu_model = BenchMLP().eval().to("cuda")
            gpu_ms = bench_cuda(gpu_model, bs, N_WARMUP, N_REPEATS)
            gpu_tp = throughput_samples_per_second(gpu_ms, bs)
            speedup = cpu_ms / gpu_ms
        else:
            gpu_ms = None; gpu_tp = None; speedup = None
        rows.append({
            "batch_size": bs,
            "cpu_mean_ms": round(cpu_ms, 3),
            "cpu_throughput": round(cpu_tp, 1),
            "gpu_mean_ms": None if gpu_ms is None else round(gpu_ms, 3),
            "gpu_throughput": None if gpu_tp is None else round(gpu_tp, 1),
            "speedup_cpu_over_gpu": None if speedup is None else round(speedup, 2),
        })

    print(f"\n{'batch':>6} {'cpu ms':>10} {'cpu img/s':>12} {'gpu ms':>10} {'gpu img/s':>12} {'speedup':>10}")
    for r in rows:
        print(f"{r['batch_size']:>6d} {r['cpu_mean_ms']:>10.2f} {r['cpu_throughput']:>12.1f} "
              f"{str(r['gpu_mean_ms']):>10s} {str(r['gpu_throughput']):>12s} {str(r['speedup_cpu_over_gpu']):>10s}")

    with open("results.json", "w") as f:
        json.dump({"cuda_available": cuda_available, "rows": rows, "batch_sizes": BATCH_SIZES}, f, indent=2)
    print("\nSaved results.json")


if __name__ == "__main__":
    main()
