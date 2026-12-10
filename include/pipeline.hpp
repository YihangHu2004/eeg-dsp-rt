#pragma once

#include <array>
#include <complex>
#include <cstddef>

#include "biquad_filter.hpp"
#include "fft.hpp"
#include "filter_coeffs.hpp"
#include "ring_buffer.hpp"

namespace eeg {

// Multi-channel real-time EEG streaming DSP pipeline.
// Processes fixed 16-sample frames (100 ms @ 160 Hz) across 64 channels with zero dynamic allocation,
// triggering a 256-point sliding-window Hann-FFT + band power update once the ring buffer fills.
template <
    std::size_t NumChannels = kNumChannels,
    std::size_t FrameSize = kFrameSize,
    std::size_t FftSize = kFftSize>
class StreamingPipeline {
    static_assert(NumChannels > 0, "NumChannels must be positive.");
    static_assert(FrameSize > 0, "FrameSize must be positive.");
    static_assert(FftSize >= FrameSize, "FftSize must be >= FrameSize.");

public:
    static constexpr std::size_t kNumRfftBins = FftSize / 2 + 1;

    StreamingPipeline() noexcept = default;

    void reset() noexcept {
        for (std::size_t ch = 0; ch < NumChannels; ++ch) {
            filters_[ch].reset();
            ring_buffers_[ch].reset();
            latest_band_powers_[ch] = BandPowers{};
            latest_rfft_[ch].fill(std::complex<double>{0.0, 0.0});
        }
        filtered_frame_.fill(0.0);
        frames_processed_ = 0;
        fft_ready_ = false;
    }

    // Process one sample-interleaved frame of length (FrameSize * NumChannels):
    // frame_interleaved[s * NumChannels + ch] = raw sample at time step s for channel ch.
    // Returns true if the 256-point sliding-window FFT was triggered on this frame.
    bool process_frame(const float* frame_interleaved) noexcept {
        for (std::size_t ch = 0; ch < NumChannels; ++ch) {
            auto& filter = filters_[ch];
            auto& rb = ring_buffers_[ch];
            for (std::size_t s = 0; s < FrameSize; ++s) {
                const double x = static_cast<double>(frame_interleaved[s * NumChannels + ch]);
                const double y = filter.process_sample(x);
                filtered_frame_[s * NumChannels + ch] = y;
                rb.push(y);
            }
        }

        ++frames_processed_;
        fft_ready_ = ring_buffers_[0].full();
        if (fft_ready_) {
            std::size_t ch = 0;
            for (; ch + 1 < NumChannels; ch += 2) {
                ring_buffers_[ch].copy_chronological(time_scratch0_);
                ring_buffers_[ch + 1].copy_chronological(time_scratch1_);
                fft_.compute_windowed_rfft_pair(
                    time_scratch0_,
                    time_scratch1_,
                    latest_rfft_[ch],
                    latest_rfft_[ch + 1],
                    fft_workspace_);
                latest_band_powers_[ch] = fft_.extract_band_powers(latest_rfft_[ch], kSampleRateHz);
                latest_band_powers_[ch + 1] =
                    fft_.extract_band_powers(latest_rfft_[ch + 1], kSampleRateHz);
            }
            if (ch < NumChannels) {
                ring_buffers_[ch].copy_chronological(time_scratch0_);
                fft_.compute_windowed_rfft(time_scratch0_, latest_rfft_[ch], fft_workspace_);
                latest_band_powers_[ch] = fft_.extract_band_powers(latest_rfft_[ch], kSampleRateHz);
            }
        }
        return fft_ready_;
    }

    [[nodiscard]] bool fft_ready() const noexcept {
        return fft_ready_;
    }

    [[nodiscard]] std::size_t frames_processed() const noexcept {
        return frames_processed_;
    }

    // Sample-interleaved filtered output for the most recent frame [FrameSize * NumChannels].
    [[nodiscard]] const std::array<double, FrameSize * NumChannels>& filtered_frame() const noexcept {
        return filtered_frame_;
    }

    [[nodiscard]] const std::array<std::complex<double>, kNumRfftBins>& channel_rfft(
        std::size_t ch) const noexcept {
        return latest_rfft_[ch];
    }

    [[nodiscard]] const std::array<BandPowers, NumChannels>& band_powers() const noexcept {
        return latest_band_powers_;
    }

private:
    std::array<BiquadCascade<kNumSosSections>, NumChannels> filters_{};
    std::array<RingBuffer<double, FftSize>, NumChannels> ring_buffers_{};
    Radix2FFT<FftSize> fft_{};

    // Pre-allocated scratch and output buffers (zero heap allocation in process_frame)
    std::array<double, FftSize> time_scratch0_{};
    std::array<double, FftSize> time_scratch1_{};
    FftWorkspace<FftSize> fft_workspace_{};
    std::array<double, FrameSize * NumChannels> filtered_frame_{};
    std::array<std::array<std::complex<double>, kNumRfftBins>, NumChannels> latest_rfft_{};
    std::array<BandPowers, NumChannels> latest_band_powers_{};

    std::size_t frames_processed_{0};
    bool fft_ready_{false};
};

}  // namespace eeg
