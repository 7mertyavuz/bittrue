#ifndef BITTRUE_AP_SHIM_HPP
#define BITTRUE_AP_SHIM_HPP

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace bittrue {

enum class Rounding { nearest_away, nearest_even, toward_zero, floor };

class Format {
public:
    constexpr Format(int bits, int frac, bool is_signed = true,
                     Rounding rounding = Rounding::nearest_away)
        : bits_(bits), frac_(frac), signed_(is_signed), rounding_(rounding) {
        if (bits < 1 || bits > 32 || frac < 0 || frac > bits) {
            throw std::invalid_argument("invalid fixed-point width or fraction");
        }
    }

    constexpr int frac() const { return frac_; }
    constexpr std::int64_t min_code() const {
        return signed_ ? -(std::int64_t{1} << (bits_ - 1)) : 0;
    }
    constexpr std::int64_t max_code() const {
        return (std::int64_t{1} << (bits_ - signed_)) - 1;
    }

    double decode(std::int64_t code) const { return std::ldexp(double(code), -frac_); }

    std::int64_t encode(double value) const {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("fixed-point inputs must be finite");
        }
        if (value <= decode(min_code())) return min_code();
        if (value >= decode(max_code())) return max_code();
        const double scaled = std::ldexp(value, frac_);
        if (rounding_ == Rounding::floor) return std::int64_t(std::floor(scaled));
        const double magnitude = std::abs(scaled);
        auto whole = std::uint64_t(magnitude);
        if (round_up(whole, magnitude - double(whole), 0.5)) ++whole;
        return scaled < 0 ? -std::int64_t(whole) : std::int64_t(whole);
    }

    // Rescale an int64 accumulator, then round and saturate at the destination.
    constexpr std::int64_t store(std::int64_t code, int source_frac) const {
        if (source_frac < 0) throw std::invalid_argument("source fraction must be nonnegative");
        const bool negative = code < 0;
        const auto magnitude = negative ? std::uint64_t{0} - std::uint64_t(code)
                                        : std::uint64_t(code);
        const auto limit = std::uint64_t(negative ? -min_code() : max_code());
        const int shift = source_frac - frac_;
        auto whole = magnitude;
        if (shift <= 0) {
            if (magnitude > (limit >> -shift)) return negative ? min_code() : max_code();
            whole <<= -shift;
        } else if (shift < 64) {
            whole >>= shift;
            const auto remainder = magnitude - (whole << shift);
            const auto half = std::uint64_t{1} << (shift - 1);
            if (round_up(whole, remainder, half) ||
                (rounding_ == Rounding::floor && negative && remainder != 0)) ++whole;
        } else {
            whole = 0;
            if ((rounding_ == Rounding::floor && negative) ||
                (shift == 64 && round_up(whole, magnitude, std::uint64_t{1} << 63))) ++whole;
        }
        if (whole > limit) return negative ? min_code() : max_code();
        return negative ? -std::int64_t(whole) : std::int64_t(whole);
    }

private:
    template<class T>
    constexpr bool round_up(std::uint64_t whole, T remainder, T half) const {
        if (rounding_ == Rounding::nearest_away) return remainder >= half;
        return rounding_ == Rounding::nearest_even &&
               (remainder > half || (remainder == half && whole % 2 != 0));
    }

    int bits_;
    int frac_;
    bool signed_;
    Rounding rounding_;
};

}  // namespace bittrue

#endif
