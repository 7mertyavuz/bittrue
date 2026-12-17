#ifndef BITTRUE_FIXED_RSQRT_HPP
#define BITTRUE_FIXED_RSQRT_HPP

#include "ap_shim.hpp"

namespace bittrue {

// Return the saturated floor of 2^output.frac() / sqrt(code * 2^-input_frac).
// Use integer division to avoid overflowing the squared comparison.
constexpr std::int64_t fixed_rsqrt(std::uint32_t code, int input_frac, const Format& output) {
    if (code == 0 || input_frac < 0 || input_frac > 63 - 2 * output.frac()) {
        throw std::invalid_argument("rsqrt requires positive code and input_frac + 2*output.frac() <= 63");
    }
    const auto limit = (std::uint64_t{1} << (input_frac + 2 * output.frac())) / code;
    std::uint64_t low = 0;
    auto high = std::uint64_t(output.max_code());
    while (low < high) {
        const auto mid = low + (high - low + 1) / 2;
        if (mid <= limit / mid) low = mid;
        else high = mid - 1;
    }
    return std::int64_t(low);
}

}  // namespace bittrue

#endif
