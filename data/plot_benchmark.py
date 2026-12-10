#!/usr/bin/env python3
"""
Automated benchmark comparing:
  1. Python 3 (Vectorized SciPy sosfilt + NumPy rfft streaming pipeline)
  2. C++17 (-O0 Debug build)
  3. C++17 (-O3 -march=native Release build)

Generates assets/benchmark.png and assets/benchmark_results.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-eeg-dsp-rt")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

from prepare_eeg import (
    BANDS,
    FFT_SIZE,
    FRAME_SIZE,
    FS_HZ,
    NUM_CHANNELS,
    compute_band_powers,
    design_sos_cascade,
)


def benchmark_python_scipy(raw_frames: np.ndarray, passes: int = 30) -> dict[str, float]:
    """
    Time an idiomatic, vectorized 64-channel streaming Python SciPy/NumPy pipeline
    processing 16-sample (100 ms) frames with persistent SOS filter states and
    256-sample sliding-window Hann RFFT + band power extraction.
    """
    sos = design_sos_cascade()
    zi = np.zeros((sos.shape[0], 2, NUM_CHANNELS), dtype=np.float64)
    ring_buf = np.zeros((FFT_SIZE, NUM_CHANNELS), dtype=np.float64)
    hann = np.hanning(FFT_SIZE).astype(np.float64)[:, None]
    window_power = float(np.sum(hann[:, 0] ** 2))

    num_frames = raw_frames.shape[0]

    # Warmup passes (fills 256-sample sliding window)
    for _ in range(3):
        for f in range(num_frames):
            frame_f64 = raw_frames[f].astype(np.float64)
            filtered, zi = signal.sosfilt(sos, frame_f64, axis=0, zi=zi)
            ring_buf[:-FRAME_SIZE] = ring_buf[FRAME_SIZE:]
            ring_buf[-FRAME_SIZE:] = filtered
            rfft_bins = np.fft.rfft(ring_buf * hann, axis=0).T
            _bp = compute_band_powers(rfft_bins, window_power)

    latencies_us: list[float] = []
    t_total_start = time.perf_counter()
    for _ in range(passes):
        for f in range(num_frames):
            t0 = time.perf_counter()
            frame_f64 = raw_frames[f].astype(np.float64)
            filtered, zi = signal.sosfilt(sos, frame_f64, axis=0, zi=zi)
            ring_buf[:-FRAME_SIZE] = ring_buf[FRAME_SIZE:]
            ring_buf[-FRAME_SIZE:] = filtered
            rfft_bins = np.fft.rfft(ring_buf * hann, axis=0).T
            bp = compute_band_powers(rfft_bins, window_power)
            t1 = time.perf_counter()
            latencies_us.append((t1 - t0) * 1e6)
    t_total_end = time.perf_counter()
    _ = float(bp[0, 2])

    arr = np.array(latencies_us, dtype=np.float64)
    total_frames = len(latencies_us)
    total_sec = t_total_end - t_total_start
    mean_us = float(np.mean(arr))
    deadline_us = (FRAME_SIZE / FS_HZ) * 1e6

    return {
        "frames_timed": total_frames,
        "mean_latency_us": mean_us,
        "p50_latency_us": float(np.percentile(arr, 50)),
        "p99_latency_us": float(np.percentile(arr, 99)),
        "min_latency_us": float(np.min(arr)),
        "max_latency_us": float(np.max(arr)),
        "frames_per_sec": total_frames / total_sec,
        "time_samples_per_sec": (total_frames * FRAME_SIZE) / total_sec,
        "channel_samples_per_sec": (total_frames * FRAME_SIZE * NUM_CHANNELS) / total_sec,
        "realtime_speedup": deadline_us / mean_us,
    }


def run_cpp_benchmark(binary_path: Path, raw_path: Path, passes: int) -> dict[str, float]:
    proc = subprocess.run(
        [str(binary_path), "--input", str(raw_path), "--passes", str(passes), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def plot_results(results: dict[str, dict[str, float]], out_png: Path) -> None:
    labels = [
        "Python 3.12\n(SciPy + NumPy)",
        "C++17 Debug\n(-O0)",
        "C++17 Release\n(-O3 -march=native)",
    ]
    keys = ["python_scipy", "cpp_O0", "cpp_O3"]

    mean_lat = [results[k]["mean_latency_us"] for k in keys]
    p99_lat = [results[k]["p99_latency_us"] for k in keys]
    throughput_m = [results[k]["channel_samples_per_sec"] / 1e6 for k in keys]

    py_vs_o3 = results["python_scipy"]["mean_latency_us"] / results["cpp_O3"]["mean_latency_us"]
    o0_vs_o3 = results["cpp_O0"]["mean_latency_us"] / results["cpp_O3"]["mean_latency_us"]

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    colors = ["#64748B", "#3B82F6", "#10B981"]
    x = np.arange(len(labels))
    width = 0.52

    # Panel 1: Per-Frame Latency (us) - Log Scale
    bars1 = ax1.bar(x, mean_lat, width=width, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax1.scatter(x, p99_lat, color="#EF4444", marker="D", s=42, zorder=4, label="p99 Latency")
    ax1.set_yscale("log")
    ax1.set_ylabel("Per-Frame Latency (µs, log scale) — Lower is Better", fontsize=10, fontweight="bold", color="#0F172A")
    ax1.set_title("100 ms Frame Latency\n(64 ch × 16 smp + 256-pt Sliding FFT)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5, color="#1E293B")
    ax1.grid(axis="y", which="both", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_ylim(top=max(p99_lat) * 4.8, bottom=min(mean_lat) * 0.35)
    ax1.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=9)

    for bar, mean_v, p99_v in zip(bars1, mean_lat, p99_lat):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(mean_v, p99_v) * 1.25,
            f"{mean_v:.1f} µs\n(p99: {p99_v:.1f} µs)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
        )

    # Panel 2: Streaming Throughput (Million channel-samples/sec)
    bars2 = ax2.bar(x, throughput_m, width=width, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax2.set_ylabel("Throughput (M channel-samples / sec) — Higher is Better", fontsize=10, fontweight="bold", color="#0F172A")
    ax2.set_title(
        f"Streaming Throughput\n(C++ -O3: {py_vs_o3:.2f}× vs SciPy, {o0_vs_o3:.1f}× vs -O0)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.5, color="#1E293B")
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_ylim(0, max(throughput_m) * 1.24)

    for bar, tp in zip(bars2, throughput_m):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            tp + max(throughput_m) * 0.025,
            f"{tp:.2f} M/s",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A",
        )

    fig.suptitle(
        "eeg-dsp-rt Real-Time Multi-Channel EEG DSP Benchmark (64 Channels @ 160 Hz, Zero External C++ Dependencies)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.91], w_pad=3.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    raw_path = repo_root / "data" / "raw.bin"
    if not raw_path.exists():
        raise FileNotFoundError(f"{raw_path} not found. Run data/prepare_eeg.py first.")

    cpp_o0_bin = repo_root / "build-debug" / "eeg_benchmark"
    cpp_o3_bin = repo_root / "build-release" / "eeg_benchmark"
    for b in (cpp_o0_bin, cpp_o3_bin):
        if not b.exists():
            raise FileNotFoundError(f"Benchmark binary {b} not found. Build Debug and Release targets first.")

    raw_f32 = np.fromfile(raw_path, dtype=np.float32).reshape(-1, NUM_CHANNELS)
    num_frames = raw_f32.shape[0] // FRAME_SIZE
    raw_frames = raw_f32[: num_frames * FRAME_SIZE].reshape(num_frames, FRAME_SIZE, NUM_CHANNELS)

    print("[benchmark] Running Python SciPy + NumPy streaming benchmark...")
    py_metrics = benchmark_python_scipy(raw_frames, passes=40)

    print("[benchmark] Running C++17 (-O0) streaming benchmark...")
    cpp_o0_metrics = run_cpp_benchmark(cpp_o0_bin, raw_path, passes=100)

    print("[benchmark] Running C++17 (-O3 -march=native) streaming benchmark...")
    cpp_o3_metrics = run_cpp_benchmark(cpp_o3_bin, raw_path, passes=300)

    results = {
        "python_scipy": py_metrics,
        "cpp_O0": cpp_o0_metrics,
        "cpp_O3": cpp_o3_metrics,
    }

    out_png = repo_root / "assets" / "benchmark.png"
    out_json = repo_root / "assets" / "benchmark_results.json"
    plot_results(results, out_png)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    py_speedup = py_metrics["mean_latency_us"] / cpp_o3_metrics["mean_latency_us"]
    o0_speedup = cpp_o0_metrics["mean_latency_us"] / cpp_o3_metrics["mean_latency_us"]

    print(f"\n[benchmark] Chart saved to {out_png}")
    print("\n| Implementation | Mean Frame Latency (µs) | p99 Frame Latency (µs) | Throughput (M ch-samples/s) | Real-Time Headroom (vs 100 ms) | Speedup vs SciPy |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, key in [
        ("Python 3.12 (`SciPy` + `NumPy`)", "python_scipy"),
        ("C++17 (`-O0` Debug)", "cpp_O0"),
        ("C++17 (`-O3 -march=native` Release)", "cpp_O3"),
    ]:
        m = results[key]
        sp = py_metrics["mean_latency_us"] / m["mean_latency_us"]
        print(
            f"| {label} | {m['mean_latency_us']:.2f} | {m['p99_latency_us']:.2f} | "
            f"{m['channel_samples_per_sec'] / 1e6:.2f} | {m['realtime_speedup']:,.0f}× | {sp:.2f}× |"
        )
    print(f"\n[benchmark] C++17 (-O3 -march=native) is {py_speedup:.2f}x faster than Python SciPy and {o0_speedup:.2f}x faster than C++17 (-O0).")


if __name__ == "__main__":
    main()
