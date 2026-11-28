#pragma once
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string>

namespace strata::draft {
// One TSV row per proposed token. The caller reads the GPU top-16 buffer only
// when tracing is enabled, after the selector has completed on its stream.
template<class Read>
bool trace_candidates(int64_t position, int32_t anchor, int count, const int32_t* picks,
                      const volatile float* confidence, Read read_top, std::string& err) {
    static const char* const path = std::getenv("STRATA_DF2_CANDIDATES");
    if (!path || !*path) return true;
    std::array<int32_t, 7 * 16> top{};
    if (!read_top(top.data(), count * 16 * sizeof(int32_t))) {
        err = "DFlash2 candidate trace download failed";
        return false;
    }
    std::ofstream file(path, std::ios::app);
    file << std::setprecision(8);
    for (int row = 0; row < count; ++row) {
        file << position << '\t' << anchor << '\t' << row << '\t' << picks[row] << '\t' << confidence[row];
        for (int i = 0; i < 16; ++i) file << '\t' << top[row*16+i];
        file << '\n';
    }
    file.close();
    if (!file) err = "cannot write DFlash2 candidate trace";
    return static_cast<bool>(file);
}
}  // namespace strata::draft
