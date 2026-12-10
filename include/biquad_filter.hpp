#pragma once

#include <array>
#include <cstddef>

#include "filter_coeffs.hpp"

namespace eeg {

// Cascaded Second-Order Sections (SOS) IIR filter using Direct Form II Transposed.
// Matches scipy.signal.sosfilt difference equations:
//   y[n]  = b0 * x[n] + z1
//   z1'   = b1 * x[n] - a1 * y[n] + z2
//   z2'   = b2 * x[n] - a2 * y[n]
template <std::size_t NumSections = kNumSosSections>
class BiquadCascade {
    static_assert(NumSections > 0, "BiquadCascade requires at least one SOS section.");

public:
    constexpr BiquadCascade() noexcept : coeffs_(kDefaultSos) {}

    constexpr explicit BiquadCascade(
        const std::array<SosSection, NumSections>& coeffs) noexcept
        : coeffs_(coeffs) {}

    void reset() noexcept {
        states_.fill(SectionState{});
    }

    [[nodiscard]] double process_sample(double x) noexcept {
        for (std::size_t s = 0; s < NumSections; ++s) {
            const SosSection& c = coeffs_[s];
            SectionState& st = states_[s];
            const double y = c.b0 * x + st.z1;
            st.z1 = c.b1 * x - c.a1 * y + st.z2;
            st.z2 = c.b2 * x - c.a2 * y;
            x = y;
        }
        return x;
    }

    void process_block(const float* in, double* out, std::size_t count) noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = process_sample(static_cast<double>(in[i]));
        }
    }

    void process_block(const double* in, double* out, std::size_t count) noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = process_sample(in[i]);
        }
    }

private:
    struct SectionState {
        double z1{0.0};
        double z2{0.0};
    };

    std::array<SosSection, NumSections> coeffs_;
    std::array<SectionState, NumSections> states_{};
};

}  // namespace eeg
