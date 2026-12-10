#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>

#include "filter_coeffs.hpp"

namespace eeg {

struct BandPowers {
    double delta{0.0};  // 0.5 - 4.0 Hz
    double theta{0.0};  // 4.0 - 8.0 Hz
    double alpha{0.0};  // 8.0 - 13.0 Hz
    double beta{0.0};   // 13.0 - 30.0 Hz
};

// Pre-allocated Structure-of-Arrays scratch workspace for SIMD-friendly in-place Radix-2 FFT.
template <std::size_t N = kFftSize>
struct FftWorkspace {
    std::array<double, N> re{};
    std::array<double, N> im{};
};

// Allocation-free iterative in-place Cooley-Tukey Radix-2 FFT + Hann window + EEG band power extractor.
template <std::size_t N = kFftSize>
class Radix2FFT {
    static_assert(N >= 2 && (N & (N - 1)) == 0, "Radix2FFT size N must be a power of two.");

public:
    static constexpr std::size_t kNumRfftBins = N / 2 + 1;
    static constexpr double kPi = 3.141592653589793238462643383279502884;

    Radix2FFT() noexcept {
        const std::size_t log2_n = compute_log2(N);
        for (std::size_t i = 0; i < N; ++i) {
            bit_rev_[i] = reverse_bits(i, log2_n);
        }

        for (std::size_t k = 0; k < N / 2; ++k) {
            const double angle = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(N);
            twiddle_re_[k] = std::cos(angle);
            twiddle_im_[k] = std::sin(angle);
        }

        double win_pow = 0.0;
        for (std::size_t n = 0; n < N; ++n) {
            const double w =
                0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(n) / static_cast<double>(N - 1)));
            hann_window_[n] = w;
            win_pow += w * w;
        }
        window_power_ = win_pow;
    }

    // Iterative in-place Radix-2 Decimation-In-Time (DIT) FFT on contiguous real/imag arrays.
    void fft_inplace(std::array<double, N>& re, std::array<double, N>& im) const noexcept {
        for (std::size_t i = 0; i < N; ++i) {
            const std::size_t rev = bit_rev_[i];
            if (i < rev) {
                std::swap(re[i], re[rev]);
                std::swap(im[i], im[rev]);
            }
        }

        for (std::size_t len = 2; len <= N; len <<= 1) {
            const std::size_t half = len >> 1;
            const std::size_t twiddle_stride = N / len;
            for (std::size_t base = 0; base < N; base += len) {
                for (std::size_t j = 0; j < half; ++j) {
                    const std::size_t tw_idx = j * twiddle_stride;
                    const double wr = twiddle_re_[tw_idx];
                    const double wi = twiddle_im_[tw_idx];

                    const std::size_t i0 = base + j;
                    const std::size_t i1 = i0 + half;

                    const double ur = re[i0];
                    const double ui = im[i0];
                    const double xr = re[i1];
                    const double xi = im[i1];

                    const double vr = xr * wr - xi * wi;
                    const double vi = xr * wi + xi * wr;

                    re[i0] = ur + vr;
                    im[i0] = ui + vi;
                    re[i1] = ur - vr;
                    im[i1] = ui - vi;
                }
            }
        }
    }

    // Apply Hann window and compute one-sided RFFT bins [0 .. N/2] for a single real channel.
    void compute_windowed_rfft(
        const std::array<double, N>& time_domain,
        std::array<std::complex<double>, kNumRfftBins>& rfft_out,
        FftWorkspace<N>& ws) const noexcept {
        for (std::size_t n = 0; n < N; ++n) {
            ws.re[n] = time_domain[n] * hann_window_[n];
            ws.im[n] = 0.0;
        }
        fft_inplace(ws.re, ws.im);
        for (std::size_t k = 0; k < kNumRfftBins; ++k) {
            rfft_out[k] = std::complex<double>(ws.re[k], ws.im[k]);
        }
    }

    // Two-for-one real FFT: packs two real channels z[n] = w[n]*(x0[n] + j*x1[n]) into a single
    // N-point complex Radix-2 FFT and unpacks both one-sided RFFTs via Hermitian symmetry.
    void compute_windowed_rfft_pair(
        const std::array<double, N>& ch0_time,
        const std::array<double, N>& ch1_time,
        std::array<std::complex<double>, kNumRfftBins>& rfft_out0,
        std::array<std::complex<double>, kNumRfftBins>& rfft_out1,
        FftWorkspace<N>& ws) const noexcept {
        for (std::size_t n = 0; n < N; ++n) {
            const double w = hann_window_[n];
            ws.re[n] = ch0_time[n] * w;
            ws.im[n] = ch1_time[n] * w;
        }
        fft_inplace(ws.re, ws.im);

        rfft_out0[0] = std::complex<double>(ws.re[0], 0.0);
        rfft_out1[0] = std::complex<double>(ws.im[0], 0.0);
        rfft_out0[N / 2] = std::complex<double>(ws.re[N / 2], 0.0);
        rfft_out1[N / 2] = std::complex<double>(ws.im[N / 2], 0.0);

        for (std::size_t k = 1; k < N / 2; ++k) {
            const std::size_t nk = N - k;
            const double zr_k = ws.re[k];
            const double zi_k = ws.im[k];
            const double zr_nk = ws.re[nk];
            const double zi_nk = ws.im[nk];

            rfft_out0[k] = std::complex<double>(0.5 * (zr_k + zr_nk), 0.5 * (zi_k - zi_nk));
            rfft_out1[k] = std::complex<double>(0.5 * (zi_k + zi_nk), 0.5 * (zr_nk - zr_k));
        }
    }

    // Compute unwindowed one-sided RFFT bins [0 .. N/2] matching numpy.fft.rfft.
    void compute_rfft(
        const std::array<double, N>& time_domain,
        std::array<std::complex<double>, kNumRfftBins>& rfft_out,
        FftWorkspace<N>& ws) const noexcept {
        ws.re = time_domain;
        ws.im.fill(0.0);
        fft_inplace(ws.re, ws.im);
        for (std::size_t k = 0; k < kNumRfftBins; ++k) {
            rfft_out[k] = std::complex<double>(ws.re[k], ws.im[k]);
        }
    }

    // Extract Parseval-normalized one-sided EEG band powers (in uV^2 when input is uV).
    [[nodiscard]] BandPowers extract_band_powers(
        const std::array<std::complex<double>, kNumRfftBins>& rfft_bins,
        double sample_rate_hz = kSampleRateHz) const noexcept {
        BandPowers bp{};
        const double df = sample_rate_hz / static_cast<double>(N);
        const double inv_norm = 1.0 / (static_cast<double>(N) * window_power_);

        for (std::size_t k = 0; k < kNumRfftBins; ++k) {
            const double freq = static_cast<double>(k) * df;
            if (freq > 30.0) {
                break;
            }
            const double re = rfft_bins[k].real();
            const double im = rfft_bins[k].imag();
            const double mag_sq = re * re + im * im;
            const double sided_factor = (k == 0 || k == N / 2) ? 1.0 : 2.0;
            const double power = mag_sq * sided_factor * inv_norm;

            if (freq >= 0.5 && freq < 4.0) {
                bp.delta += power;
            } else if (freq >= 4.0 && freq < 8.0) {
                bp.theta += power;
            } else if (freq >= 8.0 && freq < 13.0) {
                bp.alpha += power;
            } else if (freq >= 13.0 && freq <= 30.0) {
                bp.beta += power;
            }
        }
        return bp;
    }

    [[nodiscard]] const std::array<double, N>& hann_window() const noexcept {
        return hann_window_;
    }

    [[nodiscard]] double window_power() const noexcept {
        return window_power_;
    }

private:
    [[nodiscard]] static constexpr std::size_t compute_log2(std::size_t value) noexcept {
        std::size_t bits = 0;
        while ((value >> bits) > 1) {
            ++bits;
        }
        return bits;
    }

    [[nodiscard]] static constexpr std::size_t reverse_bits(
        std::size_t x, std::size_t num_bits) noexcept {
        std::size_t result = 0;
        for (std::size_t i = 0; i < num_bits; ++i) {
            result = (result << 1) | ((x >> i) & 1U);
        }
        return result;
    }

    std::array<std::size_t, N> bit_rev_{};
    std::array<double, N / 2> twiddle_re_{};
    std::array<double, N / 2> twiddle_im_{};
    std::array<double, N> hann_window_{};
    double window_power_{1.0};
};

}  // namespace eeg
