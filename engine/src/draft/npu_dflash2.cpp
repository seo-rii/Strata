#include "strata/draft/npu_dflash2.hpp"
#include "strata/quant/fp16.hpp"
#include <ze_api.h>
#include <ze_graph_ext.h>
#include <nlohmann/json.hpp>
extern "C" {
#include <hash/sha256/sha256.h>
}

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::draft {
namespace {
using Bytes = std::vector<uint8_t>;
namespace fs = std::filesystem;
constexpr int rows = 8, ring = 2064, window = 2048, width = 1024;
void check(ze_result_t rc, const std::string& op) {
    if (rc == ZE_RESULT_SUCCESS) return;
    char code[16];
    std::snprintf(code, sizeof(code), "0x%08x", static_cast<unsigned>(rc));
    throw std::runtime_error("Intel NPU " + op + " failed (" + code + ")");
}
std::string hex(const uint8_t* data, size_t n) {
    constexpr char digits[] = "0123456789abcdef";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
        s += digits[data[i] >> 4];
        s += digits[data[i] & 15];
    }
    return s;
}
std::string pack_hash(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read DFlash2 pack");
    sha256_t hash;
    sha256_init(&hash);
    std::vector<uint8_t> buf(1024 * 1024);
    while (file.read(reinterpret_cast<char*>(buf.data()), buf.size()) || file.gcount()) {
        sha256_update(&hash, buf.data(), static_cast<size_t>(file.gcount()));
    }
    if (!file.eof()) throw std::runtime_error("cannot hash DFlash2 pack");
    uint8_t digest[32];
    sha256_final(&hash, digest);
    return hex(digest, sizeof digest);
}
template<class T> void append(Bytes& dst, const T& value) {
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    dst.insert(dst.end(), p, p + sizeof(T));
}
void append_file(Bytes& dst, const fs::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto length = f.tellg();
    if (length <= 0 || length > (1LL << 30)) throw std::runtime_error("invalid NPU IR file " + path.string());
    append(dst, static_cast<uint64_t>(length));
    const auto start = dst.size();
    dst.resize(start + static_cast<size_t>(length));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(dst.data() + start), length)) throw std::runtime_error("short NPU IR file " + path.string());
}

struct Loader {
#ifdef _WIN32
    HMODULE lib = LoadLibraryExW(L"ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    ~Loader() { if (lib) FreeLibrary(lib); }
    auto sym(const char* name) { return lib ? GetProcAddress(lib, name) : nullptr; }
#else
    void* lib = dlopen("libze_loader.so.1", RTLD_LOCAL | RTLD_NOW);
    ~Loader() { if (lib) dlclose(lib); }
    auto sym(const char* name) { return lib ? dlsym(lib, name) : nullptr; }
#endif
    template<class Fn> Fn get(const char* name) {
        auto p = sym(name);
        if (!p) throw std::runtime_error(std::string("Intel Level Zero loader is missing ") + name);
        return reinterpret_cast<Fn>(p);
    }
#define ZE_FN(name) decltype(&::name) name = get<decltype(&::name)>(#name)
    ZE_FN(zeInit);
    ZE_FN(zeDriverGet);
    ZE_FN(zeDeviceGet);
    ZE_FN(zeDeviceGetProperties);
    ZE_FN(zeDriverGetExtensionFunctionAddress);
    ZE_FN(zeContextCreate);
    ZE_FN(zeContextDestroy);
    ZE_FN(zeDeviceGetCommandQueueGroupProperties);
    ZE_FN(zeCommandListCreateImmediate);
    ZE_FN(zeCommandListDestroy);
    ZE_FN(zeCommandListHostSynchronize);
    ZE_FN(zeMemAllocHost);
    ZE_FN(zeMemFree);
#undef ZE_FN
};

struct Port { void* ptr; size_t count; ze_graph_argument_precision_t precision; };
}  // namespace

struct NpuDflash2::Impl {
    Loader ze;
    ze_device_handle_t dev = nullptr;
    ze_context_handle_t ctx = nullptr;
    ze_command_list_handle_t list = nullptr;
    ze_graph_dditable_ext_t* api = nullptr;
    ze_device_graph_properties_t props{ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES};
    std::vector<void*> allocations;
    std::array<ze_graph_handle_t, 6> graphs{};
    float* tap = nullptr;
    float* hidden[2]{};
    uint16_t *cosine = nullptr, *sine = nullptr, *mask = nullptr, *updates = nullptr;
    std::array<uint16_t*, 10> cache{};
    std::array<int64_t, ring> tags;
    std::array<double, 64> frequency;

    ~Impl() {
        if (list) ze.zeCommandListHostSynchronize(list, UINT64_MAX);
        for (auto gr : graphs) if (gr) api->pfnDestroy(gr);
        for (auto p : allocations) ze.zeMemFree(ctx, p);
        if (list) ze.zeCommandListDestroy(list);
        if (ctx) ze.zeContextDestroy(ctx);
    }
    void open() {
        check(ze.zeInit(0), "zeInit");
        uint32_t n = 0;
        check(ze.zeDriverGet(&n, nullptr), "driver count");
        std::vector<ze_driver_handle_t> drivers(n);
        if (n) check(ze.zeDriverGet(&n, drivers.data()), "drivers");
        ze_driver_handle_t driver = nullptr;
        for (auto d : drivers) {
            uint32_t count = 0;
            if (ze.zeDeviceGet(d, &count, nullptr) != ZE_RESULT_SUCCESS || !count) continue;
            std::vector<ze_device_handle_t> devices(count);
            check(ze.zeDeviceGet(d, &count, devices.data()), "devices");
            for (auto device : devices) {
                ze_device_properties_t p{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
                check(ze.zeDeviceGetProperties(device, &p), "device properties");
                if (p.type == ZE_DEVICE_TYPE_VPU && p.vendorId == 0x8086) {
                    dev = device;
                    driver = d;
                    break;
                }
            }
            if (dev) break;
        }
        if (!dev) throw std::runtime_error("no Intel NPU in Level Zero");
        check(ze.zeDriverGetExtensionFunctionAddress(driver, ZE_GRAPH_EXT_NAME, reinterpret_cast<void**>(&api)), "graph extension");
        if (!api) throw std::runtime_error("Intel NPU graph extension is missing");
        check(api->pfnDeviceGetGraphProperties(dev, &props), "compiler properties");
        ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
        check(ze.zeContextCreate(driver, &cd, &ctx), "context");
        uint32_t count = 0;
        check(ze.zeDeviceGetCommandQueueGroupProperties(dev, &count, nullptr), "queue count");
        std::vector<ze_command_queue_group_properties_t> groups(count, {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
        check(ze.zeDeviceGetCommandQueueGroupProperties(dev, &count, groups.data()), "queues");
        auto it = std::find_if(groups.begin(), groups.end(), [](const auto& g) { return g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE; });
        if (it == groups.end()) throw std::runtime_error("Intel NPU has no compute queue");
        ze_command_queue_desc_t q{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
        q.ordinal = static_cast<uint32_t>(it - groups.begin());
        check(ze.zeCommandListCreateImmediate(ctx, dev, &q, &list), "immediate command list");
        std::fprintf(stderr, "strata dflash2: Intel NPU Level Zero graph compiler %u.%u\n",
                     props.compilerVersion.major, props.compilerVersion.minor);
    }
    template<class T> T* buffer(size_t count) {
        ze_host_mem_alloc_desc_t desc{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
        void* ptr = nullptr;
        check(ze.zeMemAllocHost(ctx, &desc, count * sizeof(T), 4096, &ptr), "persistent buffer");
        allocations.push_back(ptr);
        std::memset(ptr, 0, count * sizeof(T));
        return static_cast<T*>(ptr);
    }
    void build(size_t id, const fs::path& dir, const std::string& name, std::map<std::string, Port> inputs, Port output) {
        Bytes ir;
        append(ir, props.compilerVersion);
        append(ir, uint32_t{2});
        append_file(ir, dir / (name + ".xml"));
        append_file(ir, dir / (name + ".bin"));
        ze_graph_desc_t desc{ZE_STRUCTURE_TYPE_GRAPH_DESC, nullptr, ZE_GRAPH_FORMAT_NGRAPH_LITE, ir.size(), ir.data(), ""};
        auto& gr = graphs[id];
        check(api->pfnCreate(ctx, dev, &desc, &gr), "compile " + name);
        ze_graph_properties_t gp{ZE_STRUCTURE_TYPE_GRAPH_PROPERTIES};
        check(api->pfnGetProperties(gr, &gp), "compiled graph");
        bool result = false;
        for (uint32_t i = 0; i < gp.numGraphArgs; ++i) {
            ze_graph_argument_properties_t arg{ZE_STRUCTURE_TYPE_GRAPH_ARGUMENT_PROPERTIES};
            check(api->pfnGetArgumentProperties(gr, i, &arg), "graph argument");
            Port p = output;
            if (arg.type == ZE_GRAPH_ARGUMENT_TYPE_INPUT) {
                auto it = inputs.find(arg.name);
                if (it == inputs.end()) throw std::runtime_error("unexpected NPU input " + std::string(arg.name));
                p = it->second;
                inputs.erase(it);
            } else {
                if (result) throw std::runtime_error("multiple NPU graph results");
                result = true;
            }
            size_t elements = 1;
            for (auto dim : arg.dims) if (dim) {
                if (elements > p.count / dim) throw std::runtime_error("oversized NPU argument " + std::string(arg.name));
                elements *= dim;
            }
            if (elements != p.count || arg.devicePrecision != p.precision)
                throw std::runtime_error("unexpected NPU shape or precision for " + std::string(arg.name));
            check(api->pfnSetArgumentValue(gr, i, p.ptr), "bind " + std::string(arg.name));
        }
        if (!result || !inputs.empty()) throw std::runtime_error("incomplete NPU graph " + name);
        check(api->pfnAppendGraphInitialize(list, gr, nullptr, 0, nullptr), "initialize " + name);
        sync();
    }
    void sync() { check(ze.zeCommandListHostSynchronize(list, UINT64_MAX), "synchronize"); }
    void run(size_t id) {
        check(api->pfnAppendGraphExecute(list, graphs[id], nullptr, nullptr, 0, nullptr), "execute");
    }
    void positions(int64_t first) {
        for (int r = 0; r < rows; ++r) for (int d = 0; d < 64; ++d) {
            const double angle = static_cast<double>(first + r) * frequency[d];
            cosine[r*128+d] = cosine[r*128+d+64] = quant::fp32_to_fp16(static_cast<float>(std::cos(angle)));
            sine[r*128+d] = sine[r*128+d+64] = quant::fp32_to_fp16(static_cast<float>(std::sin(angle)));
        }
    }
    void init(const fs::path& dir, const fs::path& pack) {
        const auto manifest = nlohmann::json::parse(std::ifstream(dir / "manifest.json"));
        if (manifest.at("format") != 1 || manifest.at("ring") != ring || manifest.at("layers") != 5 ||
            manifest.at("block") != rows || manifest.at("pack_sha256") != pack_hash(pack))
            throw std::runtime_error("NPU manifest does not match this DFlash2 pack");
        const double theta = manifest.at("rope_theta").get<double>();
        if (!std::isfinite(theta) || theta <= 0) throw std::runtime_error("invalid NPU rope_theta");
        for (int i = 0; i < 64; ++i) frequency[i] = std::pow(theta, -static_cast<double>(i)/64);
        open();
        tags.fill(-1);
        tap = buffer<float>(rows*12800);
        for (auto& x : hidden) x = buffer<float>(rows*2560);
        cosine = buffer<uint16_t>(rows*128);
        sine = buffer<uint16_t>(rows*128);
        mask = buffer<uint16_t>(rows*(ring+rows));
        updates = buffer<uint16_t>(10*rows*width);
        for (auto& buf : cache) buf = buffer<uint16_t>(ring*width);
        constexpr auto half = ZE_GRAPH_ARGUMENT_PRECISION_FP16;
        constexpr auto fp = ZE_GRAPH_ARGUMENT_PRECISION_FP32;
        std::map<std::string, Port> common{{"cosine",{cosine,rows*128,half}}, {"sine",{sine,rows*128,half}}};
        auto context = common;
        context["taps"] = {tap,rows*12800,fp};
        build(0, dir, "context", context, {updates,10*rows*width,half});
        for (size_t l = 0; l < 5; ++l) {
            auto inputs = common;
            inputs["mask"] = {mask,rows*(ring+rows),half};
            inputs["keys"] = {cache[2*l],ring*width,half};
            inputs["values"] = {cache[2*l+1],ring*width,half};
            inputs["hidden"] = {hidden[l%2],rows*2560,fp};
            build(1+l, dir, "layer" + std::to_string(l), inputs, {hidden[(l+1)%2],rows*2560,fp});
        }
    }
};

NpuDflash2::NpuDflash2(const std::string& dir, const std::string& pack) : impl_(std::make_unique<Impl>()) { impl_->init(dir, pack); }
NpuDflash2::~NpuDflash2() = default;
float* NpuDflash2::taps() { return impl_->tap; }
float* NpuDflash2::embeddings() { return impl_->hidden[0]; }
void NpuDflash2::commit(int64_t first, int count) {
    if (first < 0 || first > INT32_MAX - rows || count < 1 || count > rows) throw std::runtime_error("invalid NPU commit range");
    auto& s = *impl_;
    std::fill(s.tap + count*12800, s.tap + rows*12800, 0.f);
    s.positions(first);
    s.run(0);
    s.sync();
    for (int r = 0; r < count; ++r) {
        const size_t slot = (first + r) % ring;
        for (size_t p = 0; p < s.cache.size(); ++p) {
            std::memcpy(s.cache[p] + slot*width, s.updates + (p*rows+r)*width, width*sizeof(uint16_t));
        }
        s.tags[slot] = first+r;
    }
}
const float* NpuDflash2::block(int64_t pos) {
    if (pos < 0 || pos > INT32_MAX - rows) throw std::runtime_error("invalid NPU block position");
    auto& s = *impl_;
    s.positions(pos);
    for (int r = 0; r < rows; ++r) {
        auto* mask = s.mask + r*(ring+rows);
        for (int i = 0; i < ring; ++i) {
            const int64_t p = s.tags[i];
            mask[i] = (p >= 0 && p < pos && pos+r-p < window) ? 0 : 0xfbff;  // -65504
        }
        std::fill(mask+ring, mask+ring+rows, uint16_t{0});
    }
    for (size_t i = 1; i <= 5; ++i) s.run(i);
    s.sync();
    return s.hidden[1];
}
void NpuDflash2::rewind(int64_t prefix) {
    for (auto& tag : impl_->tags) if (tag >= prefix) tag = -1;
}
}  // namespace strata::draft
