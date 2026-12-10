# eeg-dsp-rt

A zero-dependency, deterministic C++17 real-time digital signal processing (DSP) engine for 64-channel, 160 Hz streaming EEG signals. Verified sample-for-sample against Python `SciPy` / `NumPy` ground truth and benchmarked for sub-millisecond embedded/real-time frame latency.

![Benchmark Comparison](assets/benchmark.png)

---

## Key Engineering Highlights

- **Zero External C++ DSP Dependencies:** Cascaded Direct Form II Transposed Biquad IIR filter, fixed-capacity ring buffer, symmetric Hann window, iterative in-place Cooley–Tukey Radix-2 FFT, and Parseval-normalized EEG band power extractor implemented strictly with the C++17 standard library.
- **Real-Time / Embedded Memory Discipline:** Zero dynamic memory allocation (`new`, `malloc`, `std::vector::push_back`) in the streaming hot loop. All per-channel filter states, 256-sample sliding windows, twiddle tables, and FFT workspaces reside in fixed-size `std::array` storage (`static_assert(std::is_trivially_destructible_v<eeg::StreamingPipeline<>>)`).
- **Numerical Fidelity (`< 1e-11`, Target `< 1e-5`):** Verified on 64-channel human EEG from the PhysioNet Motor Movement/Imagery dataset (`S001R01.edf`, 160 Hz) against `scipy.signal.sosfilt` and `numpy.fft.rfft`.
- **Memory & Undefined-Behavior Safety:** Compiles cleanly under `-Wall -Wextra -Werror` and passes AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`) with zero errors and zero leaks.

---

## Streaming DSP Architecture

```text
64-ch x 16-sample Frame (100 ms @ 160 Hz, float32 uV)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  Cascaded SOS Biquad Filter (Direct Form II Transposed)  │
│  • 60 Hz IIR Notch (Q = 30, 1 SOS section)               │
│  • 0.5–45 Hz Butterworth Bandpass (4 SOS sections)       │
└───────────────────────────┬──────────────────────────────┘
                            │  64 x 16 filtered samples
                            ▼
┌──────────────────────────────────────────────────────────┐
│  Fixed-Capacity RingBuffer<double, 256> (per channel)    │
│  • Bitmask wraparound (& 255) + two-block linear copy    │
└───────────────────────────┬──────────────────────────────┘
                            │  Triggers every 100 ms once full (1.6 s window)
                            ▼
┌──────────────────────────────────────────────────────────┐
│  256-Point Hann Window + In-Place Radix-2 DIT RFFT       │
│  • Structure-of-Arrays (re/im) butterfly (no __muldc3)   │
│  • Two-for-one Hermitian packing (32 FFTs for 64 ch)     │
│  • Band Powers: Delta, Theta, Alpha, Beta (uV^2)         │
└──────────────────────────────────────────────────────────┘
```

### Notable Micro-Architectural & DSP Decisions
1. **Binary64 IIR Accumulators for Low-Cutoff Poles:** A 0.5 Hz high-pass cutoff at $f_s = 160\text{ Hz}$ places poles at $|p| \approx 0.9926$ ($a_1 = -1.9849, a_2 = 0.9853$). Ingesting `float32` ADC frames while running Direct Form II Transposed accumulators in `double` prevents pole-quantization drift and matches `scipy.signal.sosfilt` bit-for-bit.
2. **SoA Butterfly Without Annex-G Call Overhead:** Standard `std::complex<double>::operator*` invokes runtime Annex-G NaN/Inf recovery (`__muldc3`) unless `-ffast-math` is enabled. Using explicit contiguous `re[]`/`im[]` arrays preserves strict IEEE-754 accuracy while enabling SIMD FMA generation.
3. **Two-for-One Real-Channel FFT Packing:** Pairs of real windowed channels are packed into $z[n] = w[n](x_{2c}[n] + j\,x_{2c+1}[n])$, transformed via a single 256-point complex Radix-2 FFT, and separated in $O(N)$ using Hermitian conjugate symmetry $X_0[k] = \frac{1}{2}(Z[k] + Z^*[N-k])$, halving total FFT work across 64 channels.

---

## Numerical Verification vs. Python (`SciPy` / `NumPy`)

Verified via `ctest` across 100 streaming frames (10.0 s, 64 channels @ 160 Hz = 102,400 filtered samples, 85 sliding FFT updates, 701,760 complex RFFT bins, and 21,760 band power outputs):

| Stage | Ground Truth Reference | Total Comparisons | Requirement | Measured Max Abs Error |
|---|---|---:|---:|---:|
| Cascaded 5-SOS Biquad Filter | `scipy.signal.sosfilt` | 102,400 | `< 1e-5` | **`0.0` (bit-exact)** |
| 256-pt Windowed RFFT | `numpy.fft.rfft` | 701,760 complex bins | `< 1e-5` | **`1.87 × 10⁻¹²`** |
| EEG Band Power Extractor | Parseval PSD (`Delta/Theta/Alpha/Beta`) | 21,760 band values | `< 1e-5` | **`2.27 × 10⁻¹²`** |

---

## Benchmark Results

Measured on Apple Silicon (`arm64-apple-darwin`, Apple Clang 21.0, Python 3.12 with `SciPy 1.18` / `NumPy 2.5`).
Each steady-state 100 ms frame (`100,000 µs` real-time budget) executes **64 channels × 16 samples of 5-section SOS Biquad filtering + ring-buffer update + 64 channels × 256-point Hann RFFT + 4-band power integration**:

| Implementation | Mean Latency (µs) | Median p50 (µs) | p99 Latency (µs) | Throughput (M ch-samples/s) | Real-Time Headroom (vs. 100 ms) | Speedup vs. SciPy |
|---|---:|---:|---:|---:|---:|---:|
| Python 3.12 (`SciPy` + `NumPy`, vectorized) | 277.34 | 266.56 | 513.27 | 3.69 | 361× | 1.00× |
| C++17 (`-O0` Debug) | 1,560.94 | 1,532.54 | 2,399.25 | 0.66 | 64× | 0.18× |
| **C++17 (`-O3 -march=native` Release)** | **117.86** | **104.33** | **260.92** | **8.68** | **848×** | **2.35×** |

- **`-O3 -march=native` vs. `-O0`:** **13.24× speedup** (`1,560.94 µs` → `117.86 µs` per frame).
- **`-O3 -march=native` vs. vectorized `SciPy`/`NumPy`:** **2.35× lower latency** while eliminating the Python runtime and external C libraries (`FFTW`/`PocketFFT`/`BLAS`), consuming `< 0.12%` of the 100 ms real-time frame deadline (`~300 KB` total static memory footprint).

---

## Repository Structure

```text
eeg-dsp-rt/
├── CMakeLists.txt              # C++17 build configuration (Release, Debug, ASan, FetchContent GTest)
├── README.md                   # Architecture, build guide, and measured benchmarks
├── assets/
│   └── benchmark.png           # Generated latency & throughput comparison chart
├── data/
│   ├── prepare_eeg.py          # PhysioNet EEG loader / synthetic fallback + SOS designer + ref generator
│   └── plot_benchmark.py       # Automated Python SciPy vs. C++ (-O0 / -O3) benchmark & plot script
├── include/
│   ├── filter_coeffs.hpp       # Auto-generated constexpr SOS coefficients (60 Hz notch + 0.5–45 Hz BP)
│   ├── ring_buffer.hpp         # Fixed-capacity std::array ring buffer
│   ├── biquad_filter.hpp       # Direct Form II Transposed cascaded SOS filter
│   ├── fft.hpp                 # Iterative in-place Radix-2 FFT + Hann window + band power extractor
│   └── pipeline.hpp            # 64-channel 16-sample frame streaming DSP engine
├── src/
│   ├── main.cpp                # Real-time streaming CLI simulator reading data/raw.bin
│   └── benchmark.cpp           # Frame latency & throughput benchmark executable
└── tests/
    └── test_dsp.cpp            # GoogleTest suite verifying accuracy (< 1e-5) & memory safety
```

---

## Quick Start: Build, Verify & Benchmark

### 1. Prepare EEG Data & Export Filter Coefficients
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib mne

python3 data/prepare_eeg.py
```

### 2. Run Unit Tests with AddressSanitizer & UBSan
```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure -V
```

### 3. Build Release (`-O3 -march=native`) & Run Streaming Simulation
```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j

./build-release/eeg_stream data/raw.bin
```

### 4. Reproduce `-O0` vs. `-O3 -march=native` vs. Python Benchmarks
```bash
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=OFF
cmake --build build-debug -j

python3 data/plot_benchmark.py
```
