#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "pipeline.hpp"

int main(int argc, char* argv[]) {
    std::string raw_path = "data/raw.bin";
    std::size_t passes = 200;
    bool json_output = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--json") {
            json_output = true;
        } else if (arg == "--passes" && i + 1 < argc) {
            passes = static_cast<std::size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--input" && i + 1 < argc) {
            raw_path = argv[++i];
        }
    }

    std::ifstream raw_file(raw_path, std::ios::binary | std::ios::ate);
    if (!raw_file.is_open()) {
        std::cerr << "Error: unable to open '" << raw_path << "'.\n";
        return 1;
    }

    const std::streamsize byte_size = raw_file.tellg();
    raw_file.seekg(0, std::ios::beg);
    const std::size_t total_floats = static_cast<std::size_t>(byte_size) / sizeof(float);
    const std::size_t floats_per_frame = eeg::kFrameSize * eeg::kNumChannels;
    const std::size_t num_frames = total_floats / floats_per_frame;
    if (num_frames == 0) {
        std::cerr << "Error: input file contains fewer samples than one 16-sample frame.\n";
        return 1;
    }

    // Load input frames and pre-allocate latency array outside the timed hot loop.
    std::vector<float> raw_data(num_frames * floats_per_frame);
    raw_file.read(reinterpret_cast<char*>(raw_data.data()),
                  static_cast<std::streamsize>(raw_data.size() * sizeof(float)));

    static eeg::StreamingPipeline<> pipeline;
    pipeline.reset();

    // Warmup fills the 256-sample ring buffers so every timed frame runs the full
    // steady-state workload: 64-ch 5-SOS Biquad + RingBuffer + 64-ch 256-pt Hann FFT + BandPowers.
    constexpr std::size_t kWarmupPasses = 20;
    volatile double sink = 0.0;
    for (std::size_t p = 0; p < kWarmupPasses; ++p) {
        for (std::size_t f = 0; f < num_frames; ++f) {
            const float* frame_ptr = raw_data.data() + f * floats_per_frame;
            pipeline.process_frame(frame_ptr);
        }
    }
    sink = pipeline.band_powers()[0].alpha;

    const std::size_t total_timed_frames = passes * num_frames;
    std::vector<double> frame_latencies_us(total_timed_frames, 0.0);

    using Clock = std::chrono::steady_clock;
    const auto t_total_start = Clock::now();

    std::size_t idx = 0;
    double accum_guard = 0.0;
    for (std::size_t p = 0; p < passes; ++p) {
        for (std::size_t f = 0; f < num_frames; ++f) {
            const float* frame_ptr = raw_data.data() + f * floats_per_frame;
            const auto t0 = Clock::now();
            pipeline.process_frame(frame_ptr);
            const auto t1 = Clock::now();

            accum_guard += pipeline.band_powers()[f & (eeg::kNumChannels - 1)].alpha;
            frame_latencies_us[idx++] =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
    }

    const auto t_total_end = Clock::now();
    sink = sink + accum_guard;
    (void)sink;

    const double total_elapsed_sec =
        std::chrono::duration<double>(t_total_end - t_total_start).count();

    std::sort(frame_latencies_us.begin(), frame_latencies_us.end());
    const double sum_us =
        std::accumulate(frame_latencies_us.begin(), frame_latencies_us.end(), 0.0);
    const double mean_us = sum_us / static_cast<double>(total_timed_frames);
    const double p50_us = frame_latencies_us[total_timed_frames / 2];
    const double p99_us =
        frame_latencies_us[static_cast<std::size_t>(0.99 * static_cast<double>(total_timed_frames - 1))];
    const double min_us = frame_latencies_us.front();
    const double max_us = frame_latencies_us.back();

    const double total_channel_samples =
        static_cast<double>(total_timed_frames * eeg::kFrameSize * eeg::kNumChannels);
    const double total_time_steps =
        static_cast<double>(total_timed_frames * eeg::kFrameSize);
    const double channel_samples_per_sec = total_channel_samples / total_elapsed_sec;
    const double time_samples_per_sec = total_time_steps / total_elapsed_sec;
    const double frames_per_sec = static_cast<double>(total_timed_frames) / total_elapsed_sec;
    constexpr double kFrameDeadlineUs =
        (static_cast<double>(eeg::kFrameSize) / eeg::kSampleRateHz) * 1e6;  // 100,000 us
    const double realtime_factor = kFrameDeadlineUs / mean_us;

    if (json_output) {
        std::cout << std::fixed << std::setprecision(4)
                  << "{\n"
                  << "  \"frames_timed\": " << total_timed_frames << ",\n"
                  << "  \"mean_latency_us\": " << mean_us << ",\n"
                  << "  \"p50_latency_us\": " << p50_us << ",\n"
                  << "  \"p99_latency_us\": " << p99_us << ",\n"
                  << "  \"min_latency_us\": " << min_us << ",\n"
                  << "  \"max_latency_us\": " << max_us << ",\n"
                  << "  \"frames_per_sec\": " << frames_per_sec << ",\n"
                  << "  \"time_samples_per_sec\": " << time_samples_per_sec << ",\n"
                  << "  \"channel_samples_per_sec\": " << channel_samples_per_sec << ",\n"
                  << "  \"realtime_speedup\": " << realtime_factor << "\n"
                  << "}\n";
    } else {
        std::cout << std::fixed << std::setprecision(2)
                  << "=== eeg-dsp-rt Streaming Benchmark (" << total_timed_frames << " frames) ===\n"
                  << "Workload / Frame       : 64 ch x 16 samples (5-SOS Biquad) + 64 ch x 256-pt Hann FFT\n"
                  << "Frame Deadline (100ms) : " << kFrameDeadlineUs << " us\n"
                  << "Mean Latency           : " << mean_us << " us\n"
                  << "Median (p50) Latency   : " << p50_us << " us\n"
                  << "p99 Latency            : " << p99_us << " us\n"
                  << "Throughput (ch-smp/s)  : " << (channel_samples_per_sec / 1e6) << " M channel-samples/sec\n"
                  << "Throughput (64ch Hz)   : " << (time_samples_per_sec / 1e3) << " kHz multi-channel rate\n"
                  << "Real-Time Headroom     : " << realtime_factor << "x faster than 160 Hz real-time\n";
    }

    return 0;
}
