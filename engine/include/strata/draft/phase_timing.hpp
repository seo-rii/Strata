#pragma once

#include <chrono>
#include <cstdio>

namespace strata::draft {
// Absolute steady-clock bounds let a separate hardware counter sampler join
// short proposals to the subsequent target window without adding a device fence.
inline void trace_phase(const char* name, std::chrono::steady_clock::time_point start,
                        std::chrono::steady_clock::time_point end) {
    using namespace std::chrono;
    std::fprintf(stderr, "strata phase %s %lld %lld\n", name,
                 static_cast<long long>(duration_cast<nanoseconds>(start.time_since_epoch()).count()),
                 static_cast<long long>(duration_cast<nanoseconds>(end.time_since_epoch()).count()));
}
}
