"""Tests for the CPU/GPU benchmark lab."""
import json
import os
import subprocess
import sys


def _load():
    assert os.path.exists("results.json"), "results.json not found — run ./run.sh first."
    with open("results.json") as f:
        return json.load(f)


def test_script_runs():
    result = subprocess.run(
        [sys.executable, "benchmark.py"],
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, f"benchmark.py failed:\n{result.stderr}"
    assert os.path.exists("results.json")


def test_all_batch_sizes_recorded():
    r = _load()
    assert set(r["batch_sizes"]) == {16, 64, 256}
    assert len(r["rows"]) == 3
    for row in r["rows"]:
        assert row["cpu_mean_ms"] is not None and row["cpu_mean_ms"] > 0
        assert row["cpu_throughput"] > 0


def test_throughput_math_consistent_cpu():
    r = _load()
    for row in r["rows"]:
        expected = row["batch_size"] / (row["cpu_mean_ms"] / 1000.0)
        assert abs(row["cpu_throughput"] - expected) / expected < 0.05, (
            f"CPU throughput inconsistent for batch {row['batch_size']}: "
            f"got {row['cpu_throughput']:.1f}, expected {expected:.1f}"
        )


def test_cpu_throughput_grows_with_batch():
    r = _load()
    rows_sorted = sorted(r["rows"], key=lambda x: x["batch_size"])
    tps = [row["cpu_throughput"] for row in rows_sorted]
    assert tps[-1] > tps[0], (
        f"Expected CPU throughput to grow with batch size, but got {tps}. "
        "This is the core batching intuition — check your bench_cpu() function."
    )


def test_gpu_or_skip():
    r = _load()
    if r["cuda_available"]:
        for row in r["rows"]:
            assert row["gpu_mean_ms"] is not None and row["gpu_mean_ms"] > 0, (
                "CUDA is available but gpu_mean_ms is missing — bench_cuda() failed."
            )
            expected = row["batch_size"] / (row["gpu_mean_ms"] / 1000.0)
            assert abs(row["gpu_throughput"] - expected) / expected < 0.05
            assert row["speedup_cpu_over_gpu"] is not None
    else:
        for row in r["rows"]:
            assert row["gpu_mean_ms"] is None, (
                "CUDA not available yet gpu_mean_ms is populated — do not fake GPU numbers."
            )
