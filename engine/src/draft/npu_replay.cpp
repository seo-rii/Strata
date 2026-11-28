// Replay committed taps and anchor/mask embeddings without loading the target model.
#include "strata/draft/npu_dflash2.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
void load(const fs::path& path, float* dst, size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(dst), count*sizeof(float)) || f.peek() != EOF)
        throw std::runtime_error("wrong float32 input size: " + path.string());
}
int main(int argc, char** argv) {
    int repeats = 0;
    if (argc == 6 && std::string_view(argv[4]) == "--bench-block") {
        const std::string_view value(argv[5]);
        const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), repeats);
        if (ec != std::errc() || end != value.data() + value.size() || repeats < 1) return 2;
    } else if (argc != 4) {
        std::cerr << "usage: strata-npu-replay IR_DIRECTORY DF2P_PACK TRACE [--bench-block N]\n";
        return 2;
    }
    try {
        fs::path trace(argv[3]);
        std::ifstream script(trace);
        if (!script) throw std::runtime_error("cannot open trace");
        strata::draft::NpuDflash2 npu(argv[1], argv[2]);
        const auto dir = trace.parent_path();
        std::string line;
        while (std::getline(script, line)) {
            std::istringstream fields(line);
            std::string op, src, dst, extra;
            if (!(fields >> op) || op.front() == '#') continue;
            int64_t pos;
            int count;
            if (op == "commit" && fields >> pos >> count >> src && count > 0 && count <= 8) {
                load(dir / src, npu.taps(), count*12800);
                npu.commit(pos, count);
            } else if (op == "block" && fields >> pos >> src >> dst) {
                load(dir / src, npu.embeddings(), 8*2560);
                const float* result = nullptr;
                if (repeats) {
                    const std::vector<float> input(npu.embeddings(), npu.embeddings() + 8*2560);
                    std::vector<double> ms;
                    for (int i = -6; i < repeats; ++i) {
                        std::copy(input.begin(), input.end(), npu.embeddings());
                        const auto start = std::chrono::steady_clock::now();
                        result = npu.block(pos);
                        const auto elapsed = std::chrono::steady_clock::now() - start;
                        if (i >= 0) ms.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
                    }
                    std::sort(ms.begin(), ms.end());
                    std::cout << "block " << pos << " n=" << repeats << " median_ms="
                              << (ms[(repeats-1)/2] + ms[repeats/2]) / 2 << '\n';
                } else {
                    result = npu.block(pos);
                }
                std::ofstream out(dir / dst, std::ios::binary);
                out.write(reinterpret_cast<const char*>(result), 8*2560*sizeof(float));
                out.close();
                if (!out) throw std::runtime_error("cannot write block output");
            } else if (op == "rewind" && fields >> pos && pos >= 0) {
                npu.rewind(pos);
            } else {
                throw std::runtime_error("invalid trace record: " + line);
            }
            if (fields >> extra) throw std::runtime_error("trailing trace fields: " + line);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}

