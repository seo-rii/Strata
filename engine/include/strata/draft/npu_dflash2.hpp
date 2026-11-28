#pragma once
#include <cstdint>
#include <memory>
#include <string>

namespace strata::draft {

// One request owns the command list, staging buffers and all five committed K/V rings.
// Host inputs and outputs can be staged directly by CUDA or SYCL.
class NpuDflash2 {
public:
    NpuDflash2(const std::string& directory, const std::string& pack, int64_t max_context = 0);
    ~NpuDflash2();
    NpuDflash2(const NpuDflash2&) = delete;
    NpuDflash2& operator=(const NpuDflash2&) = delete;

    float* taps();        // [8, 12800], rows [0,count) are committed
    float* embeddings();  // [8, 2560], anchor followed by seven mask embeddings
    void commit(int64_t first, int count);
    const float* block(int64_t anchor_position);  // normalized [8, 2560]
    int64_t missing(int64_t first, int64_t end) const;  // committed rows absent from this window
    void rewind(int64_t prefix);  // remove committed tags at or after prefix
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}  // namespace strata::draft
