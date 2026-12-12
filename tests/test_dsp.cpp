#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <fstream>
#include <iostream>
#include <type_traits>
#include <vector>

#include "biquad_filter.hpp"
#include "fft.hpp"
#include "filter_coeffs.hpp"
#include "pipeline.hpp"
#include "ring_buffer.hpp"

// Count every heap allocation in this test binary, so the hot loop can be checked at run time.
namespace {
std::atomic<std::size_t> g_heap_allocations{0};
}  // namespace

// Every plain, array and nothrow form is replaced, so each allocation and its matching delete go
// through the same malloc/free pair (libstdc++ uses the nothrow form internally, e.g. stable_sort).
namespace {
void* counted_malloc(std::size_t size) noexcept {
    g_heap_allocations.fetch_add(1, std::memory_order_relaxed);
    return std::malloc(size == 0 ? 1 : size);
}
}  // namespace

void* operator new(std::size_t size) {
    if (void* p = counted_malloc(size)) {
        return p;
    }
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return counted_malloc(size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return counted_malloc(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

namespace {

// Compile-time verification that core real-time DSP types own no heap-allocated containers.
static_assert(std::is_trivially_destructible_v<eeg::RingBuffer<double, 256>>);
static_assert(std::is_trivially_destructible_v<eeg::BiquadCascade<>>);
static_assert(std::is_trivially_destructible_v<eeg::Radix2FFT<>>);
static_assert(std::is_trivially_destructible_v<eeg::StreamingPipeline<>>);

struct RefHeader {
    std::uint32_t magic{0};
    std::uint32_t num_channels{0};
    std::uint32_t num_samples{0};
    std::uint32_t num_fft_frames{0};
    std::uint32_t num_rfft_bins{0};
};

}  // namespace

TEST(RingBufferTest, WraparoundAndChronologicalCopy) {
    eeg::RingBuffer<int, 8> rb;
    EXPECT_EQ(rb.size(), 0U);
    EXPECT_FALSE(rb.full());

    for (int i = 1; i <= 5; ++i) {
        rb.push(i);
    }
    EXPECT_EQ(rb.size(), 5U);
    EXPECT_FALSE(rb.full());
    EXPECT_EQ(rb[0], 1);
    EXPECT_EQ(rb[4], 5);

    // Push past capacity (total 19 items -> latest 8 items are 12..19)
    for (int i = 6; i <= 19; ++i) {
        rb.push(i);
    }
    EXPECT_TRUE(rb.full());
    EXPECT_EQ(rb.size(), 8U);

    std::array<int, 8> ordered{};
    rb.copy_chronological(ordered);
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_EQ(ordered[i], static_cast<int>(12 + i));
        EXPECT_EQ(rb[i], static_cast<int>(12 + i));
    }

    rb.reset();
    EXPECT_EQ(rb.size(), 0U);
    EXPECT_FALSE(rb.full());
}

TEST(Radix2FftTest, AnalyticalSignalsAndBandIsolation) {
    constexpr std::size_t kN = 256;
    eeg::Radix2FFT<kN> fft;
    std::array<double, kN> signal{};
    std::array<std::complex<double>, kN / 2 + 1> rfft_out{};
    eeg::FftWorkspace<kN> scratch{};

    // 1. Unit impulse x[0] = 1 -> X[k] = 1 + 0j for all k
    signal.fill(0.0);
    signal[0] = 1.0;
    fft.compute_rfft(signal, rfft_out, scratch);
    for (std::size_t k = 0; k < rfft_out.size(); ++k) {
        EXPECT_NEAR(rfft_out[k].real(), 1.0, 1e-12);
        EXPECT_NEAR(rfft_out[k].imag(), 0.0, 1e-12);
    }

    // 2. Exact bin-centered cosine (bin 16 -> 10.0 Hz @ 160 Hz) + sine (bin 32 -> 20.0 Hz)
    for (std::size_t n = 0; n < kN; ++n) {
        const double phase16 = 2.0 * eeg::Radix2FFT<kN>::kPi * 16.0 * static_cast<double>(n) / 256.0;
        const double phase32 = 2.0 * eeg::Radix2FFT<kN>::kPi * 32.0 * static_cast<double>(n) / 256.0;
        signal[n] = 3.0 * std::cos(phase16) + 2.0 * std::sin(phase32);
    }
    fft.compute_rfft(signal, rfft_out, scratch);
    EXPECT_NEAR(rfft_out[16].real(), 3.0 * 128.0, 1e-10);
    EXPECT_NEAR(rfft_out[16].imag(), 0.0, 1e-10);
    EXPECT_NEAR(rfft_out[32].real(), 0.0, 1e-10);
    EXPECT_NEAR(rfft_out[32].imag(), -2.0 * 128.0, 1e-10);

    // 3. Pure 10.0 Hz Alpha wave (amplitude 10 uV -> RMS^2 = 50 uV^2) concentrates in Alpha band
    for (std::size_t n = 0; n < kN; ++n) {
        const double t = static_cast<double>(n) / eeg::kSampleRateHz;
        signal[n] = 10.0 * std::sin(2.0 * eeg::Radix2FFT<kN>::kPi * 10.0 * t);
    }
    fft.compute_windowed_rfft(signal, rfft_out, scratch);
    const eeg::BandPowers bp = fft.extract_band_powers(rfft_out, eeg::kSampleRateHz);
    EXPECT_NEAR(bp.alpha, 50.0, 0.5);
    EXPECT_LT(bp.delta, 1e-3);
    EXPECT_LT(bp.theta, 1e-2);
    EXPECT_LT(bp.beta, 1e-2);
}

TEST(BiquadFilterTest, PassbandUnityAndStopbandRejection) {
    eeg::BiquadCascade<> filter;
    constexpr std::size_t kSettlingSamples = 1600;  // 10 s settling
    constexpr std::size_t kMeasureSamples = 320;    // 2 s steady-state measurement

    auto measure_rms_gain = [&](double freq_hz) {
        filter.reset();
        double in_sq = 0.0;
        double out_sq = 0.0;
        for (std::size_t n = 0; n < kSettlingSamples + kMeasureSamples; ++n) {
            const double t = static_cast<double>(n) / eeg::kSampleRateHz;
            const double x = (freq_hz == 0.0)
                                 ? 1.0
                                 : std::sin(2.0 * eeg::Radix2FFT<>::kPi * freq_hz * t);
            const double y = filter.process_sample(x);
            if (n >= kSettlingSamples) {
                in_sq += x * x;
                out_sq += y * y;
            }
        }
        return std::sqrt(out_sq / in_sq);
    };

    // 10 Hz Alpha is squarely inside [0.5, 45] Hz passband -> near-unity gain
    EXPECT_NEAR(measure_rms_gain(10.0), 1.0, 1e-2);
    // DC (0 Hz), 60 Hz powerline notch, and 70 Hz stopband must be heavily attenuated
    EXPECT_LT(measure_rms_gain(0.0), 1e-3);
    EXPECT_LT(measure_rms_gain(60.0), 1e-3);
    EXPECT_LT(measure_rms_gain(70.0), 1e-2);
}

TEST(ScipyGroundTruthTest, StreamingPipelineMatchesSosfiltAndRfftUnder1e5) {
    std::ifstream raw_file("data/raw.bin", std::ios::binary);
    ASSERT_TRUE(raw_file.is_open()) << "Failed to open data/raw.bin. Run data/prepare_eeg.py first.";

    std::ifstream ref_file("data/scipy_ref.bin", std::ios::binary);
    ASSERT_TRUE(ref_file.is_open()) << "Failed to open data/scipy_ref.bin. Run data/prepare_eeg.py first.";

    RefHeader hdr{};
    ref_file.read(reinterpret_cast<char*>(&hdr), sizeof(RefHeader));
    ASSERT_TRUE(ref_file.good());
    ASSERT_EQ(hdr.magic, 0x45454752U);
    ASSERT_EQ(hdr.num_channels, eeg::kNumChannels);
    ASSERT_EQ(hdr.num_samples % eeg::kFrameSize, 0U);
    ASSERT_EQ(hdr.num_rfft_bins, eeg::kFftSize / 2 + 1);

    const std::size_t total_scalars =
        static_cast<std::size_t>(hdr.num_samples) * hdr.num_channels;
    std::vector<float> raw_data(total_scalars);
    raw_file.read(reinterpret_cast<char*>(raw_data.data()),
                  static_cast<std::streamsize>(total_scalars * sizeof(float)));
    ASSERT_TRUE(raw_file.good());

    std::vector<double> ref_filtered(total_scalars);
    ref_file.read(reinterpret_cast<char*>(ref_filtered.data()),
                  static_cast<std::streamsize>(total_scalars * sizeof(double)));
    ASSERT_TRUE(ref_file.good());

    const std::size_t total_rfft_complex =
        static_cast<std::size_t>(hdr.num_fft_frames) * hdr.num_channels * hdr.num_rfft_bins;
    std::vector<std::complex<double>> ref_rfft(total_rfft_complex);
    ref_file.read(reinterpret_cast<char*>(ref_rfft.data()),
                  static_cast<std::streamsize>(total_rfft_complex * sizeof(std::complex<double>)));
    ASSERT_TRUE(ref_file.good());

    const std::size_t total_bp_doubles =
        static_cast<std::size_t>(hdr.num_fft_frames) * hdr.num_channels * 4;
    std::vector<double> ref_bp(total_bp_doubles);
    ref_file.read(reinterpret_cast<char*>(ref_bp.data()),
                  static_cast<std::streamsize>(total_bp_doubles * sizeof(double)));
    ASSERT_TRUE(ref_file.good());

    // Static storage mirrors embedded SRAM placement (zero heap inside pipeline).
    static eeg::StreamingPipeline<> pipeline;
    pipeline.reset();

    const std::size_t num_frames = hdr.num_samples / eeg::kFrameSize;
    std::size_t fft_frame_counter = 0;

    double max_filter_abs_err = 0.0;
    double max_rfft_abs_err = 0.0;
    double max_bp_abs_err = 0.0;

    for (std::size_t f = 0; f < num_frames; ++f) {
        const float* frame_ptr = raw_data.data() + f * eeg::kFrameSize * eeg::kNumChannels;
        const bool triggered = pipeline.process_frame(frame_ptr);

        const bool expected_trigger = ((f + 1) * eeg::kFrameSize >= eeg::kFftSize);
        ASSERT_EQ(triggered, expected_trigger) << "Mismatch in FFT trigger at frame " << f;

        // 1. Compare every filtered sample against scipy.signal.sosfilt
        const auto& filt_frame = pipeline.filtered_frame();
        const double* ref_frame_ptr =
            ref_filtered.data() + f * eeg::kFrameSize * eeg::kNumChannels;
        for (std::size_t i = 0; i < filt_frame.size(); ++i) {
            const double err = std::abs(filt_frame[i] - ref_frame_ptr[i]);
            max_filter_abs_err = std::max(max_filter_abs_err, err);
        }

        // 2. Compare every sliding-window RFFT bin and band power against numpy.fft.rfft
        if (triggered) {
            ASSERT_LT(fft_frame_counter, hdr.num_fft_frames);
            const auto& bp_arr = pipeline.band_powers();

            for (std::size_t ch = 0; ch < eeg::kNumChannels; ++ch) {
                const auto& ch_rfft = pipeline.channel_rfft(ch);
                const std::size_t ref_rfft_offset =
                    (fft_frame_counter * eeg::kNumChannels + ch) * hdr.num_rfft_bins;

                for (std::size_t k = 0; k < hdr.num_rfft_bins; ++k) {
                    const std::complex<double> ref_val = ref_rfft[ref_rfft_offset + k];
                    const double err_re = std::abs(ch_rfft[k].real() - ref_val.real());
                    const double err_im = std::abs(ch_rfft[k].imag() - ref_val.imag());
                    const double err_mag = std::abs(ch_rfft[k] - ref_val);
                    max_rfft_abs_err = std::max({max_rfft_abs_err, err_re, err_im, err_mag});
                }

                const std::size_t ref_bp_offset =
                    (fft_frame_counter * eeg::kNumChannels + ch) * 4;
                max_bp_abs_err = std::max({
                    max_bp_abs_err,
                    std::abs(bp_arr[ch].delta - ref_bp[ref_bp_offset + 0]),
                    std::abs(bp_arr[ch].theta - ref_bp[ref_bp_offset + 1]),
                    std::abs(bp_arr[ch].alpha - ref_bp[ref_bp_offset + 2]),
                    std::abs(bp_arr[ch].beta - ref_bp[ref_bp_offset + 3]),
                });
            }
            ++fft_frame_counter;
        }
    }

    EXPECT_EQ(fft_frame_counter, hdr.num_fft_frames);

    std::cout << "[  METRICS ] Max abs error vs scipy.signal.sosfilt : " << max_filter_abs_err << "\n"
              << "[  METRICS ] Max abs error vs numpy.fft.rfft       : " << max_rfft_abs_err << "\n"
              << "[  METRICS ] Max abs error vs Python band powers   : " << max_bp_abs_err << "\n";

    EXPECT_LT(max_filter_abs_err, 1e-5);
    EXPECT_LT(max_rfft_abs_err, 1e-5);
    EXPECT_LT(max_bp_abs_err, 1e-5);
}

TEST(AllocationTest, ProcessFrameNeverTouchesTheHeap) {
    // The counter must see ordinary allocations, or the zero below would prove nothing.
    const std::size_t before_probe = g_heap_allocations.load();
    std::vector<int> probe(static_cast<std::size_t>(std::rand() % 7 + 64));
    probe[0] = 1;
    ASSERT_GT(g_heap_allocations.load(), before_probe) << "allocation counter is not active";

    static eeg::StreamingPipeline<> pipeline;
    pipeline.reset();
    std::array<float, eeg::kFrameSize * eeg::kNumChannels> frame{};

    constexpr std::size_t kFrames = 200;  // well past the first FFT (frame 15)
    std::size_t ffts = 0;
    const std::size_t before = g_heap_allocations.load();
    for (std::size_t f = 0; f < kFrames; ++f) {
        for (std::size_t s = 0; s < eeg::kFrameSize; ++s) {
            const double t = static_cast<double>(f * eeg::kFrameSize + s) / eeg::kSampleRateHz;
            for (std::size_t ch = 0; ch < eeg::kNumChannels; ++ch) {
                frame[s * eeg::kNumChannels + ch] = static_cast<float>(
                    10.0 * std::sin(2.0 * eeg::Radix2FFT<>::kPi * (8.0 + 0.1 * static_cast<double>(ch)) * t) +
                    15.0 * std::sin(2.0 * eeg::Radix2FFT<>::kPi * 60.0 * t));
            }
        }
        ffts += pipeline.process_frame(frame.data()) ? 1 : 0;
    }
    const std::size_t during = g_heap_allocations.load() - before;

    EXPECT_EQ(ffts, kFrames - (eeg::kFftSize / eeg::kFrameSize - 1));
    EXPECT_EQ(during, 0U) << during << " heap allocations inside " << kFrames << " process_frame calls";
    std::cout << "[  METRICS ] Heap allocations in " << kFrames << " frames (" << ffts << " FFT updates): "
              << during << "\n";
}
