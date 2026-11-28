// Replay committed taps and anchor/mask embeddings without loading the target model.
#include "strata/draft/npu_dflash2.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;
void load(const fs::path& path, float* dst, size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char*>(dst), count*sizeof(float)) || f.peek() != EOF)
        throw std::runtime_error("wrong float32 input size: " + path.string());
}
int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: strata-npu-replay IR_DIRECTORY DF2P_PACK TRACE\n";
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
                auto result = npu.block(pos);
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

