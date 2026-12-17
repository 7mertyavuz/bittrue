#include <bittrue/ap_shim.hpp>
#include <bittrue/fixed_rsqrt.hpp>

#include <cassert>
#include <iostream>
#include <limits>
#include <string>

using bittrue::Format;
using bittrue::Rounding;

static_assert(Format(8, 2).store(-3, 3) == -2);
static_assert(Format(8, 2, true, Rounding::nearest_even).store(-5, 3) == -2);
static_assert(Format(32, 32, false).store(1, 0) == 4294967295LL);
static_assert(Format(8, 0).store(std::numeric_limits<std::int64_t>::min(), 64) == -1);
static_assert(bittrue::fixed_rsqrt(4, 0, Format(16, 8)) == 128);

int main(int argc, char** argv) {
    if (argc == 1) {
        assert(Format(8, 2).encode(-0.375) == -2);
        assert(Format(8, 2, false).encode(-1) == 0);
        assert(bittrue::fixed_rsqrt(2, 0, Format(16, 8)) == 181);
        assert(bittrue::fixed_rsqrt(1, 30, Format(8, 6)) == 127);
        std::cout << "C++17 fixed-point checks passed\n";
        return 0;
    }
    if (argc != 2 || std::string(argv[1]) != "--vectors") return 2;
    char operation;
    int bits, frac, rounding;
    bool is_signed;
    while (std::cin >> operation >> bits >> frac >> is_signed >> rounding) {
        const Format fmt(bits, frac, is_signed, static_cast<Rounding>(rounding));
        if (operation == 'q') {
            double value;
            if (!(std::cin >> value)) return 2;
            std::cout << fmt.encode(value) << '\n';
        } else if (operation == 's') {
            std::int64_t code;
            int source_frac;
            if (!(std::cin >> code >> source_frac)) return 2;
            std::cout << fmt.store(code, source_frac) << '\n';
        } else if (operation == 'r') {
            std::uint32_t code;
            int source_frac;
            if (!(std::cin >> code >> source_frac)) return 2;
            std::cout << bittrue::fixed_rsqrt(code, source_frac, fmt) << '\n';
        } else {
            return 2;
        }
    }
    return std::cin.eof() ? 0 : 2;
}
