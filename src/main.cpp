#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#include "pipeline.hpp"

int main(int argc, char* argv[]) {
    const std::string raw_path = (argc > 1) ? argv[1] : "data/raw.bin";
    std::ifstream raw_file(raw_path, std::ios::binary);
    if (!raw_file.is_open()) {
        std::cerr << "Error: unable to open '" << raw_path
                  << "'. Run 'python3 data/prepare_eeg.py' first.\n";
        return 1;
    }

    // Static allocation keeps the 64-channel DSP state out of the heap.
    static eeg::StreamingPipeline<> pipeline;
    pipeline.reset();

    std::array<float, eeg::kFrameSize * eeg::kNumChannels> frame_buffer{};
    const std::streamsize frame_bytes =
        static_cast<std::streamsize>(frame_buffer.size() * sizeof(float));

    std::cout << "=========================================================================\n"
              << " eeg-dsp-rt | 64-Channel @ 160 Hz Real-Time EEG Streaming DSP Pipeline\n"
              << " Frame: 16 samples (100 ms) | Sliding FFT: 256-pt Hann (1.6 s, 0.625 Hz)\n"
              << "=========================================================================\n"
              << std::left << std::setw(10) << "Frame"
              << std::setw(10) << "Time(s)"
              << std::right << std::setw(13) << "Delta(uV^2)"
              << std::setw(13) << "Theta(uV^2)"
              << std::setw(13) << "Alpha(uV^2)"
              << std::setw(13) << "Beta(uV^2)" << "\n"
              << "-------------------------------------------------------------------------\n";

    std::size_t frame_idx = 0;
    std::size_t fft_updates = 0;

    while (raw_file.read(reinterpret_cast<char*>(frame_buffer.data()), frame_bytes)) {
        const bool fft_triggered = pipeline.process_frame(frame_buffer.data());
        const double timestamp_sec =
            static_cast<double>((frame_idx + 1) * eeg::kFrameSize) / eeg::kSampleRateHz;

        if (fft_triggered) {
            ++fft_updates;
            // Compute spatial mean band power across all 64 EEG channels
            eeg::BandPowers mean_bp{};
            const auto& ch_bp = pipeline.band_powers();
            for (std::size_t ch = 0; ch < eeg::kNumChannels; ++ch) {
                mean_bp.delta += ch_bp[ch].delta;
                mean_bp.theta += ch_bp[ch].theta;
                mean_bp.alpha += ch_bp[ch].alpha;
                mean_bp.beta += ch_bp[ch].beta;
            }
            constexpr double kInvCh = 1.0 / static_cast<double>(eeg::kNumChannels);
            mean_bp.delta *= kInvCh;
            mean_bp.theta *= kInvCh;
            mean_bp.alpha *= kInvCh;
            mean_bp.beta *= kInvCh;

            // Print first FFT frame, every 5th frame (0.5 s), and the final frame
            if (fft_updates == 1 || (frame_idx + 1) % 5 == 0) {
                std::cout << std::left << std::setw(10) << frame_idx
                          << std::fixed << std::setprecision(2) << std::setw(10) << timestamp_sec
                          << std::right << std::setprecision(3)
                          << std::setw(13) << mean_bp.delta
                          << std::setw(13) << mean_bp.theta
                          << std::setw(13) << mean_bp.alpha
                          << std::setw(13) << mean_bp.beta << "\n";
            }
        }
        ++frame_idx;
    }

    std::cout << "-------------------------------------------------------------------------\n"
              << "Stream complete: processed " << frame_idx << " frames ("
              << (frame_idx * eeg::kFrameSize) << " samples/ch, "
              << fft_updates << " sliding 256-pt FFT updates across 64 channels).\n";
    return 0;
}
