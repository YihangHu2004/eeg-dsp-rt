#!/usr/bin/env python3
"""
Automated benchmark and signal visualization script comparing:
  1. Python 3 (Vectorized SciPy sosfilt + NumPy rfft streaming pipeline)
  2. C++17 (-O0 Debug build)
  3. C++17 (-O3 -march=native Release build)

Generates light/dark GitHub-ready charts:
  - assets/benchmark.png & assets/benchmark-dark.png
  - assets/signal-light.png & assets/signal-dark.png
"""

from __future__ import annotations

import argparse
import json
import os
import struct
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
    FFT_SIZE,
    FRAME_SIZE,
    FS_HZ,
    NUM_CHANNELS,
    REF_MAGIC,
    compute_band_powers,
    design_sos_cascade,
)


def benchmark_python_scipy(raw_frames: np.ndarray, passes: int = 40) -> dict[str, float]:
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


def get_theme(dark: bool) -> dict[str, str]:
    if dark:
        return {
            "bg": "#0D1117",
            "panel": "#161B22",
            "text": "#E6EDF3",
            "muted": "#8B949E",
            "border": "#30363D",
            "grid": "#30363D",
            "bar_edge": "#E6EDF3",
            "py": "#6E7681",
            "o0": "#58A6FF",
            "o3": "#3FB950",
            "p99": "#F85149",
            "raw": "#8B949E",
            "filt": "#3FB950",
            "notch": "#F85149",
        }
    return {
        "bg": "#FFFFFF",
        "panel": "#FFFFFF",
        "text": "#0F172A",
        "muted": "#475569",
        "border": "#CBD5E1",
        "grid": "#CBD5E1",
        "bar_edge": "#1E293B",
        "py": "#64748B",
        "o0": "#3B82F6",
        "o3": "#10B981",
        "p99": "#EF4444",
        "raw": "#94A3B8",
        "filt": "#0F766E",
        "notch": "#DC2626",
    }


def plot_benchmark_chart(results: dict[str, dict[str, float]], out_png: Path, dark: bool = False) -> None:
    th = get_theme(dark)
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
        "axes.edgecolor": th["border"],
        "axes.linewidth": 1.0,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.5), dpi=220)
    fig.patch.set_facecolor(th["bg"])
    for ax in (ax1, ax2):
        ax.set_facecolor(th["panel"])
        ax.tick_params(colors=th["text"])
        for spine in ax.spines.values():
            spine.set_color(th["border"])

    colors = [th["py"], th["o0"], th["o3"]]
    x = np.arange(len(labels))
    width = 0.52

    # Panel 1: Per-Frame Latency (us) - Log Scale
    bars1 = ax1.bar(x, mean_lat, width=width, color=colors, edgecolor=th["bar_edge"], linewidth=0.8, zorder=3)
    ax1.scatter(x, p99_lat, color=th["p99"], marker="D", s=44, zorder=4, label="p99 latency")
    ax1.set_yscale("log")
    ax1.set_ylabel("Per-Frame Latency (µs, log scale) — Lower is Better", fontsize=9.8, fontweight="bold", color=th["text"])
    ax1.set_title("100 ms Frame Latency\n(64 ch × 16 smp + 256-pt Sliding FFT)", fontsize=10.5, fontweight="bold", color=th["text"], pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.3, color=th["text"])
    ax1.grid(axis="y", which="both", linestyle="--", color=th["grid"], alpha=0.4, zorder=0)
    ax1.set_ylim(top=max(p99_lat) * 4.8, bottom=min(mean_lat) * 0.35)
    leg = ax1.legend(loc="upper right", frameon=True, facecolor=th["panel"], edgecolor=th["border"], fontsize=9)
    for t in leg.get_texts():
        t.set_color(th["text"])

    for bar, mean_v, p99_v in zip(bars1, mean_lat, p99_lat):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(mean_v, p99_v) * 1.25,
            f"{mean_v:.1f} µs\n(p99: {p99_v:.1f} µs)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=th["text"],
        )

    # Panel 2: Streaming Throughput (Million channel-samples/sec)
    bars2 = ax2.bar(x, throughput_m, width=width, color=colors, edgecolor=th["bar_edge"], linewidth=0.8, zorder=3)
    ax2.set_ylabel("Throughput (M channel-samples / sec) — Higher is Better", fontsize=9.8, fontweight="bold", color=th["text"])
    ax2.set_title(
        f"Streaming Throughput\n(C++ -O3: {py_vs_o3:.2f}× vs SciPy, {o0_vs_o3:.1f}× vs -O0)",
        fontsize=10.5,
        fontweight="bold",
        color=th["text"],
        pad=10,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.3, color=th["text"])
    ax2.grid(axis="y", linestyle="--", color=th["grid"], alpha=0.4, zorder=0)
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
            color=th["text"],
        )

    fig.suptitle(
        "eeg-dsp-rt Benchmark — 64 Channels @ 160 Hz (Zero External C++ Dependencies)",
        fontsize=11.8,
        fontweight="bold",
        color=th["text"],
        y=0.97,
    )
    fig.tight_layout(rect=[0.01, 0.01, 0.99, 0.91], w_pad=3.2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor=th["bg"])
    plt.close(fig)


def plot_signal_overview(raw_path: Path, ref_path: Path, out_png: Path, dark: bool = False) -> None:
    """
    Generate a 3-panel visual proof from the real PhysioNet EEG recording:
      1. Time-domain raw (+60 Hz mains hum) vs. filtered Channel 0 waveform (2.0-5.0 s)
      2. Power spectral density (0-80 Hz) showing 60 Hz notch chasm & 0.5-45 Hz passband
      3. Streaming 64-channel mean band power trajectory (Delta/Theta/Alpha/Beta)
    """
    th = get_theme(dark)
    raw_f32 = np.fromfile(raw_path, dtype=np.float32).reshape(-1, NUM_CHANNELS)

    with ref_path.open("rb") as f:
        magic, n_ch, n_smp, n_fft, n_bins = struct.unpack("<5I", f.read(20))
        assert magic == REF_MAGIC
        filtered = np.frombuffer(f.read(n_smp * n_ch * 8), dtype=np.float64).reshape(n_smp, n_ch)
        _rfft = f.read(n_fft * n_ch * n_bins * 16)
        band_powers = np.frombuffer(f.read(n_fft * n_ch * 4 * 8), dtype=np.float64).reshape(n_fft, n_ch, 4)

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": th["border"],
        "axes.linewidth": 1.0,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4), dpi=220)
    fig.patch.set_facecolor(th["bg"])
    for ax in axes:
        ax.set_facecolor(th["panel"])
        ax.tick_params(colors=th["text"], labelsize=8.8)
        for spine in ax.spines.values():
            spine.set_color(th["border"])

    # Panel 1: Time domain (Channel 0, 2.0s to 5.0s steady state)
    ax0 = axes[0]
    t = np.arange(n_smp) / FS_HZ
    mask = (t >= 2.0) & (t <= 5.0)
    ax0.plot(t[mask], raw_f32[mask, 0], color=th["raw"], lw=0.85, alpha=0.8, label="Raw + 60 Hz hum")
    ax0.plot(t[mask], filtered[mask, 0], color=th["filt"], lw=1.25, label="Filtered (0.5–45 Hz)")
    ax0.set_title("1. Time-Domain Filtering (Ch 0)", fontsize=10.2, fontweight="bold", color=th["text"], pad=8)
    ax0.set_xlabel("Time (s)", fontsize=9.2, color=th["text"])
    ax0.set_ylabel("Amplitude (µV)", fontsize=9.2, color=th["text"])
    ax0.grid(True, linestyle="--", color=th["grid"], alpha=0.35)
    leg0 = ax0.legend(loc="upper right", frameon=True, facecolor=th["panel"], edgecolor=th["border"], fontsize=8.2)
    for txt in leg0.get_texts():
        txt.set_color(th["text"])

    # Panel 2: Welch PSD before vs after filtering (showing 60 Hz notch & 45 Hz rolloff)
    ax1 = axes[1]
    steady = slice(320, n_smp)
    f_raw, p_raw = signal.welch(raw_f32[steady, :].astype(np.float64), fs=FS_HZ, nperseg=256, axis=0)
    f_flt, p_flt = signal.welch(filtered[steady, :], fs=FS_HZ, nperseg=256, axis=0)
    psd_raw_db = 10.0 * np.log10(np.mean(p_raw, axis=1) + 1e-12)
    psd_flt_db = 10.0 * np.log10(np.mean(p_flt, axis=1) + 1e-12)

    band_shades = [
        (0.5, 4.0, "#6366F1", "δ"),
        (4.0, 8.0, "#0EA5E9", "θ"),
        (8.0, 13.0, "#10B981", "α"),
        (13.0, 30.0, "#F59E0B", "β"),
    ]
    for lo, hi, col, sym in band_shades:
        ax1.axvspan(lo, hi, color=col, alpha=0.14 if not dark else 0.18, zorder=0)
        ax1.text((lo + hi) / 2.0, 27.5, sym, ha="center", va="top", fontsize=8.5, fontweight="bold", color=col)

    ax1.plot(f_raw, psd_raw_db, color=th["raw"], lw=1.1, alpha=0.85, label="Raw EEG (64-ch avg)")
    ax1.plot(f_flt, psd_flt_db, color=th["filt"], lw=1.5, label="5-SOS Filtered")
    ax1.axvline(60.0, color=th["notch"], linestyle=":", lw=1.1, alpha=0.9)
    ax1.annotate(
        "60 Hz notch",
        xy=(60.0, -34.0),
        xytext=(46.0, -23.0),
        fontsize=8.2,
        fontweight="bold",
        color=th["notch"],
        arrowprops=dict(arrowstyle="->", color=th["notch"], lw=1.0),
    )
    ax1.set_xlim(0, 80)
    ax1.set_ylim(-55, 30)
    ax1.set_title("2. Power Spectral Density (64-ch Avg)", fontsize=10.2, fontweight="bold", color=th["text"], pad=8)
    ax1.set_xlabel("Frequency (Hz)", fontsize=9.2, color=th["text"])
    ax1.set_ylabel("PSD (dB re µV²/Hz)", fontsize=9.2, color=th["text"])
    ax1.grid(True, linestyle="--", color=th["grid"], alpha=0.35)
    leg1 = ax1.legend(loc="lower left", frameon=True, facecolor=th["panel"], edgecolor=th["border"], fontsize=8.2)
    for txt in leg1.get_texts():
        txt.set_color(th["text"])

    # Panel 3: Streaming band power evolution (85 sliding 256-pt FFT updates @ 100 ms)
    ax2 = axes[2]
    t_fft = (np.arange(n_fft) + (FFT_SIZE // FRAME_SIZE)) * (FRAME_SIZE / FS_HZ)
    mean_bp = band_powers.mean(axis=1)  # (85, 4)
    band_styles = [
        ("Delta (0.5–4 Hz)", "#6366F1"),
        ("Theta (4–8 Hz)", "#0EA5E9"),
        ("Alpha (8–13 Hz)", "#10B981"),
        ("Beta (13–30 Hz)", "#F59E0B"),
    ]
    for i, (name, col) in enumerate(band_styles):
        ax2.plot(t_fft, mean_bp[:, i], color=col, lw=1.45, label=name)
    ax2.set_title("3. Streaming Band Power (100 ms Frames)", fontsize=10.2, fontweight="bold", color=th["text"], pad=8)
    ax2.set_xlabel("Stream Time (s)", fontsize=9.2, color=th["text"])
    ax2.set_ylabel("Mean Band Power (µV²)", fontsize=9.2, color=th["text"])
    ax2.set_xlim(t_fft[0], t_fft[-1])
    ax2.grid(True, linestyle="--", color=th["grid"], alpha=0.35)
    leg2 = ax2.legend(loc="upper right", frameon=True, facecolor=th["panel"], edgecolor=th["border"], fontsize=7.8)
    for txt in leg2.get_texts():
        txt.set_color(th["text"])

    fig.tight_layout(pad=1.6, w_pad=2.0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, facecolor=th["bg"])
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark eeg-dsp-rt and render README charts.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Re-render light/dark charts from existing assets/benchmark_results.json without re-timing.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    raw_path = repo_root / "data" / "raw.bin"
    ref_path = repo_root / "data" / "scipy_ref.bin"
    assets_dir = repo_root / "assets"
    out_json = assets_dir / "benchmark_results.json"

    if not raw_path.exists() or not ref_path.exists():
        raise FileNotFoundError("data/raw.bin or data/scipy_ref.bin missing. Run data/prepare_eeg.py first.")

    if args.plot_only and out_json.exists():
        results = json.loads(out_json.read_text(encoding="utf-8"))
    else:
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
        assets_dir.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    plot_benchmark_chart(results, assets_dir / "benchmark.png", dark=False)
    plot_benchmark_chart(results, assets_dir / "benchmark-dark.png", dark=True)
    plot_signal_overview(raw_path, ref_path, assets_dir / "signal-light.png", dark=False)
    plot_signal_overview(raw_path, ref_path, assets_dir / "signal-dark.png", dark=True)

    py_metrics = results["python_scipy"]
    cpp_o0_metrics = results["cpp_O0"]
    cpp_o3_metrics = results["cpp_O3"]
    py_speedup = py_metrics["mean_latency_us"] / cpp_o3_metrics["mean_latency_us"]
    o0_speedup = cpp_o0_metrics["mean_latency_us"] / cpp_o3_metrics["mean_latency_us"]

    print(f"[benchmark] Saved light/dark charts to {assets_dir}")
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
