// Test-only matched intervention for the 356H token-path experiment.
#pragma once
#include "strata/draft/phase_timing.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::draft {
class NpuBlockControl {
    using Clock = std::chrono::steady_clock;
    struct Record {
        int64_t pos;
        double expected_ms;
        std::vector<float> input, output;
    };
    std::vector<Record> records_;
    std::string mask_;
    size_t next_ = 0;
#ifdef _WIN32
    HANDLE timer_ = nullptr;
#endif
    template<class Deadline> void wait_until(Deadline end) {
#ifdef _WIN32
        if (timer_) {
            const auto ticks = std::chrono::duration_cast<std::chrono::nanoseconds>(end-Clock::now()).count()/100;
            if (ticks <= 0) return;
            LARGE_INTEGER relative;
            relative.QuadPart = -ticks;
            if (!SetWaitableTimer(timer_, &relative, 0, nullptr, nullptr, FALSE) ||
                WaitForSingleObject(timer_, INFINITE) != WAIT_OBJECT_0)
                throw std::runtime_error("NPU block-control timer failed");
            return;
        }
#endif
        std::this_thread::sleep_until(end);
    }
    static std::vector<float> rows(const std::filesystem::path& path) {
        std::vector<float> values(8 * 2560);
        std::ifstream file(path, std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(float)) || file.peek() != EOF)
            throw std::runtime_error("invalid NPU block-control fixture " + path.string());
        return values;
    }
public:
    ~NpuBlockControl() {
#ifdef _WIN32
        if (timer_) CloseHandle(timer_);
#endif
    }
    void load() {
        const char* path = std::getenv("STRATA_BENCH_NPU_CONTROL");
        if (!path) return;
        const auto base = std::filesystem::path(path).parent_path();
        std::ifstream file(path);
        int64_t pos;
        double ms;
        std::string input, output;
        while (file >> pos >> ms >> input >> output) {
            if (!(ms > 0 && ms < 5000)) throw std::runtime_error("invalid NPU block-control duration");
            records_.push_back({pos, ms, rows(base/input), rows(base/output)});
        }
        const char* mask = std::getenv("STRATA_BENCH_NPU_MASK");
        mask_ = mask ? mask : "";
        if (!file.eof() || records_.empty() || mask_.size() != records_.size() || mask_.find_first_not_of("01") != std::string::npos)
            throw std::runtime_error("invalid NPU block-control mask or fixture");
#ifdef _WIN32
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (!timer_) throw std::runtime_error("cannot create high-resolution NPU block-control timer");
#endif
    }
    template<class Execute> void run(int64_t pos, const float* input, float* output, Execute execute) {
        if (records_.empty()) { execute(); return; }
        if (next_ == records_.size()) throw std::runtime_error("unexpected block after fixture");
        const auto& r = records_[next_];
        if (r.pos != pos || std::memcmp(r.input.data(), input, r.input.size()*sizeof(float)) != 0)
            throw std::runtime_error("proposal position or embedding differs from fixture");
        const bool active = mask_[next_++] == '1';
        using Ms = std::chrono::duration<double, std::milli>;
        const auto start = Clock::now();
        const auto deadline = start + Ms(std::max(80.0, r.expected_ms * 1.5));
        if (active) {
            wait_until(deadline - Ms(r.expected_ms));
            const auto begin = Clock::now();
            execute();
            trace_phase("control_active", begin, Clock::now());
        }
        wait_until(deadline);
        // Both interventions feed the identical rows through the real head and verifier.
        std::memcpy(output, r.output.data(), r.output.size()*sizeof(float));
        trace_phase(active ? "control_work" : "control_sleep", start, Clock::now());
    }
};
}
