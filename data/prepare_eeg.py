#!/usr/bin/env python3
"""
Prepare 64-channel 160 Hz EEG data, design cascaded IIR SOS filters
(60 Hz notch + 0.5-45 Hz Butterworth bandpass), export C++17 filter
coefficients to include/filter_coeffs.hpp, and generate ground-truth
reference outputs (data/raw.bin and data/scipy_ref.bin) using SciPy/NumPy.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
import numpy as np
from scipy import signal

# System constants
NUM_CHANNELS = 64
FS_HZ = 160.0
FRAME_SIZE = 16          # 100 ms per streaming frame
FFT_SIZE = 256           # 1.6 s sliding FFT window (0.625 Hz bin spacing)
DURATION_SEC = 10        # 10 s recording -> 1600 samples (100 frames, 85 sliding FFTs)
NUM_SAMPLES = int(FS_HZ * DURATION_SEC)

NOTCH_FREQ_HZ = 60.0
NOTCH_Q = 30.0
BP_LOW_HZ = 0.5
BP_HIGH_HZ = 45.0
BP_ORDER = 4

REF_MAGIC = 0x45454752   # "EEGR"

# EEG frequency bands (Hz): [low, high) except Beta includes 30.0 Hz bin
BANDS = (
    ("Delta", 0.5, 4.0, False),
    ("Theta", 4.0, 8.0, False),
    ("Alpha", 8.0, 13.0, False),
    ("Beta", 13.0, 30.0, True),
)


def load_or_synthesize_eeg(require_real: bool = False) -> tuple[np.ndarray, str]:
    """
    Attempt to load Subject 1 Run 1 (64-ch, 160 Hz) from the PhysioNet EEG Motor
    Movement/Imagery dataset via MNE. Falls back to a realistic multi-sine + pink
    noise + 60 Hz powerline synthetic EEG recording if offline.

    Returns array of shape (NUM_SAMPLES, NUM_CHANNELS) in microvolts (float32).
    With require_real=True (used by CI) the synthetic fallback is an error instead.
    """
    repo_root = Path(__file__).resolve().parent.parent
    mne_cache = repo_root / "mne_data"

    try:
        import mne

        mne_cache.mkdir(parents=True, exist_ok=True)
        edf_paths = mne.datasets.eegbci.load_data(
            subjects=1,
            runs=[1],
            path=str(mne_cache),
            update_path=False,
            verbose="ERROR",
        )
        raw = mne.io.read_raw_edf(edf_paths[0], preload=True, verbose="ERROR")
        mne.datasets.eegbci.standardize(raw)
        raw.pick("eeg")

        if int(round(raw.info["sfreq"])) != int(FS_HZ):
            raw.resample(FS_HZ, verbose="ERROR")

        data_v = raw.get_data(start=0, stop=NUM_SAMPLES)  # (ch, samples) in Volts
        if data_v.shape[0] >= NUM_CHANNELS and data_v.shape[1] >= NUM_SAMPLES:
            # Convert Volts -> microvolts (uV) and inject realistic 60 Hz mains hum
            # so the 60 Hz notch filter is actively stressed on real recordings too.
            data_uv = (data_v[:NUM_CHANNELS, :NUM_SAMPLES].T * 1e6).astype(np.float64)
            t = np.arange(NUM_SAMPLES, dtype=np.float64)[:, None] / FS_HZ
            phase = np.linspace(0.0, np.pi, NUM_CHANNELS, dtype=np.float64)[None, :]
            mains_60hz = 15.0 * np.sin(2.0 * np.pi * 60.0 * t + phase)
            return (data_uv + mains_60hz).astype(np.float32), "PhysioNet EEGBCI (S001R01, 64ch @ 160Hz)"
        reason = f"recording has shape {data_v.shape}, need ({NUM_CHANNELS}, {NUM_SAMPLES})"
    except Exception as exc:
        reason = f"MNE PhysioNet download unavailable ({exc})"
    if require_real:
        raise SystemExit(f"[prepare_eeg] --require-real: {reason}")
    print(f"[prepare_eeg] {reason}; using synthetic fallback.")

    # Realistic multi-band EEG + DC drift + 60 Hz mains hum + 55 Hz EMG artifact (in uV)
    rng = np.random.default_rng(42)
    t = np.arange(NUM_SAMPLES, dtype=np.float64)[:, None] / FS_HZ
    ch_idx = np.arange(NUM_CHANNELS, dtype=np.float64)[None, :]

    delta = (12.0 + 3.0 * np.cos(0.1 * ch_idx)) * np.sin(2.0 * np.pi * 2.2 * t + 0.05 * ch_idx)
    theta = (8.0 + 2.0 * np.sin(0.2 * ch_idx)) * np.sin(2.0 * np.pi * 6.0 * t + 0.11 * ch_idx)
    alpha = (18.0 + 6.0 * np.cos(0.15 * ch_idx)) * np.sin(2.0 * np.pi * 10.5 * t + 0.08 * ch_idx)
    beta = (6.0 + 1.5 * np.sin(0.25 * ch_idx)) * np.sin(2.0 * np.pi * 21.0 * t + 0.17 * ch_idx)

    # Out-of-band interferences that must be rejected by the filter cascade
    dc_drift = 40.0 + 5.0 * np.sin(2.0 * np.pi * 0.08 * t + 0.03 * ch_idx)
    mains_60hz = 25.0 * np.sin(2.0 * np.pi * 60.0 * t + 0.04 * ch_idx)
    emg_55hz = 7.5 * np.sin(2.0 * np.pi * 55.0 * t + 0.21 * ch_idx)
    white_noise = rng.normal(0.0, 2.5, size=(NUM_SAMPLES, NUM_CHANNELS))

    synth = delta + theta + alpha + beta + dc_drift + mains_60hz + emg_55hz + white_noise
    return synth.astype(np.float32), "Synthetic Multi-Band EEG + 60Hz Noise (64ch @ 160Hz)"


def design_sos_cascade() -> np.ndarray:
    """Design 60 Hz IIR notch + 0.5-45 Hz 4th-order Butterworth bandpass as SOS."""
    b_notch, a_notch = signal.iirnotch(w0=NOTCH_FREQ_HZ, Q=NOTCH_Q, fs=FS_HZ)
    sos_notch = signal.tf2sos(b_notch, a_notch)
    sos_bp = signal.butter(
        N=BP_ORDER,
        Wn=[BP_LOW_HZ, BP_HIGH_HZ],
        btype="bandpass",
        fs=FS_HZ,
        output="sos",
    )
    sos = np.vstack([sos_notch, sos_bp]).astype(np.float64)
    if not np.allclose(sos[:, 3], 1.0, atol=1e-15):
        sos = sos / sos[:, 3:4]
    return sos


def export_filter_coeffs_hpp(sos: np.ndarray, out_path: Path) -> None:
    """Export SOS coefficients as a zero-dependency C++17 constexpr header."""
    lines = [
        "#pragma once",
        "// Auto-generated by data/prepare_eeg.py using scipy.signal.",
        "// Cascade: 60 Hz IIR Notch (Q=30) + 0.5-45 Hz 4th-order Butterworth Bandpass @ 160 Hz.",
        "",
        "#include <array>",
        "#include <cstddef>",
        "",
        "namespace eeg {",
        "",
        "inline constexpr std::size_t kNumChannels = 64;",
        "inline constexpr double kSampleRateHz = 160.0;",
        "inline constexpr std::size_t kFrameSize = 16;",
        "inline constexpr std::size_t kFftSize = 256;",
        f"inline constexpr std::size_t kNumSosSections = {sos.shape[0]};",
        "",
        "// Normalized Second-Order Section (a0 == 1.0):",
        "// H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)",
        "struct SosSection {",
        "    double b0;",
        "    double b1;",
        "    double b2;",
        "    double a1;",
        "    double a2;",
        "};",
        "",
        "inline constexpr std::array<SosSection, kNumSosSections> kDefaultSos = {{",
    ]

    for row in sos:
        b0, b1, b2, _a0, a1, a2 = row
        lines.append(
            f"    {{{b0:.17g}, {b1:.17g}, {b2:.17g}, {a1:.17g}, {a2:.17g}}},"
        )

    lines.extend([
        "}};",
        "",
        "}  // namespace eeg",
        "",
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def compute_band_powers(rfft_bins: np.ndarray, window_power: float) -> np.ndarray:
    """
    Compute Parseval-normalized band powers (uV^2) from one-sided RFFT bins.
    rfft_bins shape: (..., FFT_SIZE // 2 + 1)
    Returns shape: (..., 4) for [Delta, Theta, Alpha, Beta].
    """
    n_bins = FFT_SIZE // 2 + 1
    freqs = np.arange(n_bins, dtype=np.float64) * (FS_HZ / FFT_SIZE)
    mag_sq = np.abs(rfft_bins) ** 2

    scale = np.full(n_bins, 2.0 / (FFT_SIZE * window_power), dtype=np.float64)
    scale[0] = 1.0 / (FFT_SIZE * window_power)
    scale[-1] = 1.0 / (FFT_SIZE * window_power)
    bin_power = mag_sq * scale

    out = np.zeros(rfft_bins.shape[:-1] + (len(BANDS),), dtype=np.float64)
    for idx, (_name, f_lo, f_hi, include_hi) in enumerate(BANDS):
        if include_hi:
            mask = (freqs >= f_lo) & (freqs <= f_hi)
        else:
            mask = (freqs >= f_lo) & (freqs < f_hi)
        out[..., idx] = np.sum(bin_power[..., mask], axis=-1)
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"
    include_dir = repo_root / "include"
    data_dir.mkdir(parents=True, exist_ok=True)

    raw_f32, source_desc = load_or_synthesize_eeg(require_real="--require-real" in sys.argv[1:])
    assert raw_f32.shape == (NUM_SAMPLES, NUM_CHANNELS)
    assert raw_f32.dtype == np.float32

    raw_path = data_dir / "raw.bin"
    raw_f32.tofile(raw_path)

    sos = design_sos_cascade()
    hpp_path = include_dir / "filter_coeffs.hpp"
    export_filter_coeffs_hpp(sos, hpp_path)

    # Filter exact quantized float32 input in float64 precision (matching SciPy default)
    raw_f64 = raw_f32.astype(np.float64)
    filtered = signal.sosfilt(sos, raw_f64, axis=0)  # (NUM_SAMPLES, NUM_CHANNELS)

    # Sliding-window 256-point Hann-windowed RFFT triggered every 16-sample frame once full
    hann = np.hanning(FFT_SIZE).astype(np.float64)
    window_power = float(np.sum(hann * hann))

    num_frames = NUM_SAMPLES // FRAME_SIZE
    first_fft_frame = (FFT_SIZE // FRAME_SIZE) - 1  # frame 15 (after 256 samples)
    fft_frames = list(range(first_fft_frame, num_frames))
    num_fft_frames = len(fft_frames)
    num_rfft_bins = FFT_SIZE // 2 + 1

    rfft_all = np.empty((num_fft_frames, NUM_CHANNELS, num_rfft_bins), dtype=np.complex128)
    for out_idx, frame_idx in enumerate(fft_frames):
        end_sample = (frame_idx + 1) * FRAME_SIZE
        start_sample = end_sample - FFT_SIZE
        segment = filtered[start_sample:end_sample, :]  # (256, 64)
        windowed = segment * hann[:, None]
        rfft_all[out_idx] = np.fft.rfft(windowed, axis=0).T  # (64, 129)

    band_powers_all = compute_band_powers(rfft_all, window_power)  # (85, 64, 4)

    # Save binary reference file:
    # Header: 5 x uint32 [magic, num_channels, num_samples, num_fft_frames, num_rfft_bins]
    # Section 1: filtered samples [num_samples, num_channels] float64
    # Section 2: rfft complex bins [num_fft_frames, num_channels, num_rfft_bins, 2] float64 (interleaved re, im)
    # Section 3: band powers [num_fft_frames, num_channels, 4] float64
    ref_path = data_dir / "scipy_ref.bin"
    header = struct.pack(
        "<5I",
        REF_MAGIC,
        NUM_CHANNELS,
        NUM_SAMPLES,
        num_fft_frames,
        num_rfft_bins,
    )
    rfft_interleaved = np.ascontiguousarray(rfft_all.view(np.float64))
    with ref_path.open("wb") as f:
        f.write(header)
        f.write(np.ascontiguousarray(filtered, dtype=np.float64).tobytes())
        f.write(rfft_interleaved.tobytes())
        f.write(np.ascontiguousarray(band_powers_all, dtype=np.float64).tobytes())

    mean_bp = band_powers_all.mean(axis=(0, 1))
    print(f"[prepare_eeg] Source         : {source_desc}")
    print(f"[prepare_eeg] Saved raw EEG  : {raw_path} ({raw_path.stat().st_size:,} bytes, shape={raw_f32.shape}, float32)")
    print(f"[prepare_eeg] Saved SOS C++  : {hpp_path} ({sos.shape[0]} biquad sections)")
    print(f"[prepare_eeg] Saved SciPy ref: {ref_path} ({ref_path.stat().st_size:,} bytes, {num_fft_frames} FFT frames)")
    print(
        f"[prepare_eeg] Mean Band Power (uV^2): "
        f"Delta={mean_bp[0]:.3f}, Theta={mean_bp[1]:.3f}, "
        f"Alpha={mean_bp[2]:.3f}, Beta={mean_bp[3]:.3f}"
    )


if __name__ == "__main__":
    main()
