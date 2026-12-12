<h1 align="center">eeg-dsp-rt</h1>

<p align="center">
  <b>64-channel 160 Hz EEG filtering and sliding FFT in 36 µs per 100 ms frame.</b><br>
  A zero-dependency, allocation-free C++17 streaming DSP engine whose filter output is bit-identical to SciPy and whose FFT agrees with NumPy to within 2 × 10⁻¹².
</p>

<p align="center">
  <a href="https://github.com/YihangHu2004/eeg-dsp-rt/actions/workflows/ci.yml"><img src="https://github.com/YihangHu2004/eeg-dsp-rt/actions/workflows/ci.yml/badge.svg" alt="ci"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white" alt="C++17">
  <img src="https://img.shields.io/badge/C%2B%2B_dependencies-none-brightgreen" alt="no C++ runtime dependencies (tests fetch GoogleTest)">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#verification-against-scipy">Verification</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#project-layout">Project layout</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/signal-dark.png">
    <img src="assets/signal-light.png" width="880" alt="Three-panel visualization on real PhysioNet 64-channel 160 Hz EEG: left shows raw time-domain EEG with 60 Hz powerline hum versus the cleaned 0.5–45 Hz signal; middle shows 64-channel average PSD with a >50 dB notch drop at 60 Hz and shaded Delta, Theta, Alpha, and Beta bands; right shows streaming band power over 10 seconds updated every 100 ms.">
  </picture>
</p>
<p align="center"><sub>Real PhysioNet 64-ch EEG (<code>S001R01</code>, 160 Hz) + 60 Hz mains hum → 5-SOS Biquad filter → 256-pt sliding Hann RFFT band power every 100 ms</sub></p>

Offline EEG algorithms are prototyped in Python with `SciPy` and `NumPy`, but embedded hardware, wearables, and
low-latency BCI pipelines need deterministic C++ with no runtime dependencies and no heap allocation in the hot loop.
`eeg-dsp-rt` implements the complete streaming path from scratch using only the C++17 standard library—cascaded SOS
Biquad filtering, fixed-capacity ring buffers, an iterative in-place Radix-2 FFT with two-for-one real-channel packing,
and Parseval-normalized band power extraction—and verifies every output sample against `SciPy` on real 64-channel EEG.

## Results

| Metric | Measured Result |
|---|---|
| **Filter accuracy vs. `scipy.signal.sosfilt`** | **`0.0`** max abs error across all 102,400 samples (bit-exact IEEE-754) |
| **FFT accuracy vs. `numpy.fft.rfft`** | **`1.87 × 10⁻¹²`** max abs error across 701,760 complex bins (target `< 1e-5`) |
| **Band power accuracy** | **`2.27 × 10⁻¹²`** max abs error across 21,760 Delta/Theta/Alpha/Beta values |
| **Steady-state 100 ms frame latency** | **`35.83 µs`** mean / **`35.42 µs`** median (**2,791×** faster than 160 Hz real-time) |
| **Speedup** | **`2.09×`** faster than vectorized Python `SciPy`/`NumPy` |
| **Memory discipline** | **`0`** heap allocations across 200 frames, counted at run time; **`299.5 KB`** fixed static footprint; ASan + UBSan clean |

## Quick start

Requires CMake 3.16+, a C++17 compiler (`clang++` or `g++`), and Python 3.10+ (`numpy`, `scipy`) to generate the
filter coefficients and ground-truth reference binaries.

```bash
git clone https://github.com/YihangHu2004/eeg-dsp-rt.git
cd eeg-dsp-rt

# 1. Fetch PhysioNet S001R01 EEG (falls back to synthetic multi-band + 60 Hz noise if offline),
#    export include/filter_coeffs.hpp, and write data/raw.bin + data/scipy_ref.bin
python3 -m venv .venv && source .venv/bin/activate
pip install numpy scipy matplotlib mne
python3 data/prepare_eeg.py          # add --require-real to fail instead of using synthetic data

# 2. Build and verify accuracy + memory safety under AddressSanitizer & UBSan
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DENABLE_ASAN=ON
cmake --build build-asan -j
ctest --test-dir build-asan --output-on-failure -V

# 3. Build Release (-O3 -march=native) and simulate real-time 100 ms streaming
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j
./build-release/eeg_stream data/raw.bin
```

## How it works

```text
  64 ch × 16 samples (100 ms frame, float32 µV)
         │
         ▼
  ┌───────────────────────────────────────────────────────────┐
  │  BiquadCascade<5>  (Direct Form II Transposed, double)    │
  │  60 Hz notch (Q = 30)  +  0.5–45 Hz 4th-order Butterworth │
  └────────────────────────────┬──────────────────────────────┘
                               │  64 × 16 filtered samples
                               ▼
  ┌───────────────────────────────────────────────────────────┐
  │  RingBuffer<double, 256> × 64  (fixed std::array)         │
  │  bitmask wraparound (& 255) + two-block linear copy       │
  └────────────────────────────┬──────────────────────────────┘
                               │  every 100 ms once 1.6 s window fills
                               ▼
  ┌───────────────────────────────────────────────────────────┐
  │  Radix2FFT<256>  (SoA iterative DIT + Hann window)        │
  │  two-for-one Hermitian packing (32 FFTs for 64 channels)  │
  │  → Delta (0.5–4), Theta (4–8), Alpha (8–13), Beta (13–30) │
  └───────────────────────────────────────────────────────────┘
```

1. **Cascaded SOS IIR filtering (`include/biquad_filter.hpp`).** Each channel passes through 5 normalized second-order
   sections using the Direct Form II Transposed recurrence matching `scipy.signal.sosfilt`:
   $$y[n] = b_0 x[n] + z_1,\quad z_1' = b_1 x[n] - a_1 y[n] + z_2,\quad z_2' = b_2 x[n] - a_2 y[n]$$
   At $f_s = 160\text{ Hz}$, a $0.5\text{ Hz}$ high-pass cutoff places poles close to the unit circle
   ($a_1 = -1.9849,\ a_2 = 0.9853$). Raw ADC samples are ingested as `float32`, while filter accumulators run in
   `double` to eliminate pole-quantization drift and limit cycles.
2. **Sliding window (`include/ring_buffer.hpp`).** Each channel writes into a fixed `std::array<double, 256>` ring
   buffer (`1.6 s` window, $\Delta f = 0.625\text{ Hz}$). Power-of-two capacity replaces modulo with `& 255`, and
   `copy_chronological()` unrolls oldest-to-newest samples in two contiguous `std::copy_n` blocks.
3. **Iterative in-place Radix-2 FFT + band power (`include/fft.hpp`).** Bit-reversal indices, twiddle factors, and the
   symmetric Hann window are precomputed once at construction. Because all 64 channels are real-valued, adjacent pairs
   are packed as $z[n] = w[n](x_{2c}[n] + j\,x_{2c+1}[n])$, transformed in one 256-point complex FFT, and separated
   via Hermitian symmetry:
   $$X_0[k] = \tfrac{1}{2}\!\left(Z[k] + Z^*[N-k]\right),\quad X_1[k] = \tfrac{1}{2j}\!\left(Z[k] - Z^*[N-k]\right)$$
   This cuts total FFT compute strictly in half (32 complex FFTs per frame instead of 64) with zero precision loss.
   One-sided band power is Parseval-normalized by $N \sum_n w[n]^2$.

## Verification against SciPy

`tests/test_dsp.cpp` runs under both `Debug + ASan/UBSan` and `Release (-O3 -march=native)` on every CI push, on
Ubuntu and macOS. It tests ring-buffer wraparound, analytical DFT impulses/tones, steady-state stopband attenuation
(`0 Hz`, `60 Hz`, `70 Hz`), and full streaming replay of 10 seconds of 64-channel PhysioNet EEG (100 frames of 16
samples, 85 sliding FFT updates). CI downloads the real recording and runs `prepare_eeg.py --require-real`, so it fails
instead of quietly testing on the synthetic fallback that offline local runs use:

| Stage | Ground Truth | Samples / Bins Checked | Tolerance | Max Abs Error |
|---|---|---:|---:|---:|
| Cascaded 5-SOS Biquad | `scipy.signal.sosfilt` | 102,400 samples | `< 1e-5` | **`0.0`** |
| Windowed 256-pt RFFT | `numpy.fft.rfft` | 701,760 complex bins | `< 1e-5` | **`1.87 × 10⁻¹²`** |
| Band powers (δ, θ, α, β) | Parseval PSD in Python | 21,760 values | `< 1e-5` | **`2.27 × 10⁻¹²`** |

**No heap allocation in the hot loop** is checked at run time: the test binary replaces the global `operator new`
with a counter, confirms the counter sees an ordinary `std::vector`, then runs 200 frames (185 FFT updates) through
`process_frame` and requires the count to stay at `0`. Planting a single `std::vector` inside `process_frame` makes
the test fail with 200 allocations. Separately, the core DSP types own no heap containers, enforced at compile time:

```cpp
static_assert(std::is_trivially_destructible_v<eeg::RingBuffer<double, 256>>);
static_assert(std::is_trivially_destructible_v<eeg::BiquadCascade<>>);
static_assert(std::is_trivially_destructible_v<eeg::Radix2FFT<>>);
static_assert(std::is_trivially_destructible_v<eeg::StreamingPipeline<>>);
```

## Performance

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmark-dark.png">
    <img src="assets/benchmark.png" width="840" alt="Two-panel benchmark chart comparing Python 3.12 SciPy+NumPy, C++17 Debug (-O0), and C++17 Release (-O3 -march=native): mean per-frame latency is 75.0 us for SciPy, 490.8 us for -O0 and 35.8 us for -O3, which reaches 28.6 M channel-samples/sec (2.09x faster than SciPy).">
  </picture>
</p>

Measured on an Apple M5 on AC power with no other heavy work running (Apple Clang 21.0, Python 3.12 with `SciPy 1.18` / `NumPy 2.5`). Each timed steady-state frame
(`100,000 µs` real-time budget) processes **64 channels × 16 samples of 5-SOS Biquad filtering + ring buffer update +
64 channels × 256-point Hann RFFT + 4-band power integration** (`30,000` timed frames for C++ `-O3`, `10,000` for
`-O0`, `4,000` for vectorized Python):

| Implementation | Mean Latency (µs) | Median p50 (µs) | p99 Latency (µs) | Throughput (M ch-smp/s) | Real-Time Headroom | Speedup vs. SciPy |
|---|---:|---:|---:|---:|---:|---:|
| Python 3.12 (`SciPy` + `NumPy`, vectorized) | 75.04 | 73.92 | 93.83 | 13.64 | 1,333× | 1.00× |
| C++17 Debug (`-O0`) | 490.81 | 486.17 | 530.88 | 2.09 | 204× | 0.15× |
| **C++17 Release (`-O3 -march=native`)** | **35.83** | **35.42** | **44.29** | **28.57** | **2,791×** | **2.09×** |

Timings move with machine load: under heavy background load all three rows slowed down about 3× together (an
earlier version of this README reported `118 µs` for `-O3`), so compare rows from the same run and look at the median.

### What made it 2× faster than vectorized SciPy/NumPy

- **Eliminating `libc++` Annex-G `__muldc3` overhead.** Without `-ffast-math`, `std::complex<double>::operator*`
  inserts runtime NaN/Inf recovery calls on every butterfly (65,536 calls per frame). Switching the FFT scratch
  buffer to contiguous Structure-of-Arrays (`re[]`, `im[]`) keeps strict IEEE-754 accuracy and removed about 18% of the
  frame time during development.
- **Two-for-one real-channel Hermitian packing.** Packing channel pairs into a single complex FFT halves the FFT count
  from 64 to 32 per frame while keeping RFFT error at `1.87 × 10⁻¹²`.
- **Channel-outer filter loop locality.** Processing all 16 samples of a channel before advancing keeps all five biquad
  `z1, z2` state pairs in floating-point registers and keeps ring-buffer writes L1-resident.
- **Fixed static memory footprint (`306,712 bytes` = `299.5 KB` total for 64 channels):**
  - `64 × BiquadCascade<5>`: `17,920 B` (`280 B / ch`)
  - `64 × RingBuffer<double, 256>`: `132,096 B` (`2,064 B / ch`)
  - `Radix2FFT<256>` precomputed tables + scratch workspaces: `14,344 B`
  - Pre-allocated filtered frame, RFFT spectrum, and band-power output buffers: `142,352 B`

## Project layout

```text
CMakeLists.txt             C++17 build (Release -O3 -march=native, Debug -O0, ASan, FetchContent GTest)
include/
  filter_coeffs.hpp        auto-generated constexpr 5-SOS coefficients (60 Hz notch + 0.5–45 Hz BP)
  ring_buffer.hpp          fixed-capacity std::array ring buffer
  biquad_filter.hpp        Direct Form II Transposed cascaded SOS filter
  fft.hpp                  SoA iterative in-place Radix-2 FFT, dual-channel real packing, band power
  pipeline.hpp             64-channel 16-sample frame streaming engine (zero dynamic allocation)
src/
  main.cpp                 real-time streaming simulator printing 64-ch band powers from data/raw.bin
  benchmark.cpp            frame latency (mean/p50/p99) and throughput benchmark (--json supported)
tests/
  test_dsp.cpp             GoogleTest accuracy (< 1e-5 vs SciPy), run-time heap-allocation count, compile-time checks
data/
  prepare_eeg.py           PhysioNet EEGBCI loader (with synthetic fallback), SOS designer, ref generator
  plot_benchmark.py        runs Python SciPy vs C++ (-O0 / -O3) and renders light/dark README charts
assets/
  signal-{light,dark}.png  time-domain filtering, PSD notch response, and streaming band power
  benchmark{,-dark}.png    latency and throughput comparison charts
.github/workflows/ci.yml   Ubuntu + macOS CI (ASan/UBSan + Release verification)
```

<details>
<summary><b>Reproducing benchmarks and regenerating all charts</b></summary>

```bash
# Build both unoptimized (-O0) and native-optimized (-O3 -march=native) benchmark binaries
cmake -S . -B build-debug -DCMAKE_BUILD_TYPE=Debug -DBUILD_TESTING=OFF
cmake --build build-debug -j

cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j

# Run standalone C++ benchmark
./build-release/eeg_benchmark --input data/raw.bin --passes 300

# Run full Python SciPy vs C++ (-O0 / -O3) benchmark and regenerate all light/dark PNGs
python3 data/plot_benchmark.py
```

</details>

## Limitations and design boundaries

- **Causal phase response.** Streaming IIR filtering is causal and introduces nonlinear phase delay near the 0.5 Hz and
  45 Hz band edges (unlike offline zero-phase `sosfiltfilt`, which requires future lookahead).
- **Double-precision SRAM/FPU assumption.** Using `double` guarantees bit-exact agreement with `SciPy` for poles near
  $|p| \approx 0.993$ and fits comfortably in ~300 KB of RAM; bare-metal Cortex-M0/M4 targets without hardware FP64
  would need Q31 fixed-point biquads or carefully scaled `float32` sections.
- **Single-threaded frame execution.** One core uses about `0.04%` of the 100 ms deadline at 64 channels; scaling to
  1,024+ high-density channels at kilohertz sample rates would benefit from sharding channel subsets across threads.
- **Fixed Radix-2 window.** Frequency resolution is fixed at $160 / 256 = 0.625\text{ Hz}$ (`FftSize` is a compile-time
  power-of-two template parameter).

## License

Code: [MIT](LICENSE) © Yihang Hu.
Sample EEG recording (`S001R01.edf`): [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) (ODC-BY 1.0), accessed via [MNE-Python](https://mne.tools/).
