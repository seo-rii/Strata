#include "strata/draft/npu_dflash2.hpp"
#include "strata/draft/phase_timing.hpp"
#include "strata/quant/fp16.hpp"
#ifdef STRATA_NPU_BLOCK_CONTROL
#include "npu_block_control.hpp"
#endif
#include <ze_api.h>
#include <ze_graph_ext.h>
#if __has_include(<ze_command_queue_npu_ext.h>)
#include <ze_command_queue_npu_ext.h>
#endif
#include <nlohmann/json.hpp>
extern "C" {
#include <hash/sha256/sha256.h>
}

#include <algorithm>
#include <array>
#include <chrono>
#include <new>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <system_error>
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
constexpr int rows = 8, full_ring = 2064, window = 2048, width = 1024;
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
    ZE_FN(zeDriverGetProperties);
    ZE_FN(zeDriverGetExtensionProperties);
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
    uint32_t queue_ordinal = 0;
    bool block_turbo = false;
    ze_graph_dditable_ext_t* api = nullptr;
    ze_device_graph_properties_t props{ZE_STRUCTURE_TYPE_DEVICE_GRAPH_PROPERTIES};
    std::string cache_device;
    struct AlignedDelete {
        void operator()(uint8_t* p) const { ::operator delete(p, std::align_val_t(4096)); }
    };
    std::vector<std::unique_ptr<uint8_t, AlignedDelete>> native_images;
#ifdef _WIN32
    struct Unmap {
        void operator()(const void* view) const { UnmapViewOfFile(view); }
    };
    std::vector<std::unique_ptr<const void, Unmap>> native_views;
#endif
    std::vector<void*> allocations;
    std::array<ze_graph_handle_t, 6> graphs{};
    size_t block_graphs = 5;
    size_t ring = full_ring;
    float* tap = nullptr;
    float* hidden[2]{};
    uint16_t *cosine = nullptr, *sine = nullptr, *mask = nullptr, *updates = nullptr;
    std::array<uint16_t*, 10> cache{};
    std::vector<int64_t> tags;
#ifdef STRATA_NPU_BLOCK_CONTROL
    NpuBlockControl control;
#endif
    std::array<double, 64> frequency;
    fs::path trace_dir;
    std::ofstream trace;
    uint64_t record = 0;

    void trace_binary(const std::string& name, const float* values, size_t count) {
        std::ofstream out(trace_dir / name, std::ios::binary);
        out.write(reinterpret_cast<const char*>(values), count*sizeof(float));
        out.close();
        if (!out) throw std::runtime_error("cannot write NPU trace " + name);
    }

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
                    cache_device = hex(p.uuid.id, sizeof p.uuid.id);
                    break;
                }
            }
            if (dev) break;
        }
        if (!dev) throw std::runtime_error("no Intel NPU in Level Zero");
        ze_driver_properties_t driver_props{ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES};
        check(ze.zeDriverGetProperties(driver, &driver_props), "driver version");
        cache_device += "-" + std::to_string(driver_props.driverVersion);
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
        queue_ordinal = static_cast<uint32_t>(it - groups.begin());
        const char* turbo = std::getenv("STRATA_DF2_NPU_TURBO");
        block_turbo = turbo && std::strcmp(turbo, "block") == 0;
        const bool queue_turbo = turbo && std::strcmp(turbo, "1") == 0;
        if (block_turbo || queue_turbo) {
#ifdef ZE_COMMAND_QUEUE_NPU_EXT_NAME
            uint32_t count = 0;
            check(ze.zeDriverGetExtensionProperties(driver, &count, nullptr), "queue extensions");
            std::vector<ze_driver_extension_properties_t> extensions(count);
            check(ze.zeDriverGetExtensionProperties(driver, &count, extensions.data()), "queue extension properties");
            if (std::none_of(extensions.begin(), extensions.end(), [](const auto& ext) {
                return std::strcmp(ext.name, ZE_COMMAND_QUEUE_NPU_EXT_NAME) == 0;
            })) throw std::runtime_error("Intel NPU driver does not advertise queue turbo support");
#else
            throw std::runtime_error("Intel NPU turbo requires the Level Zero NPU command queue extension header");
#endif
        }
        list = create_list(queue_turbo);
        if (queue_turbo || block_turbo) std::fprintf(stderr, "strata dflash2: NPU turbo hint for %s\n",
                                                      block_turbo ? "candidate blocks" : "the queue lifetime");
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
    bool create_native(const uint8_t* data, size_t size, ze_graph_handle_t& graph) {
        ze_graph_desc_t desc{ZE_STRUCTURE_TYPE_GRAPH_DESC, nullptr, ZE_GRAPH_FORMAT_NATIVE, size, data, ""};
        if (api->pfnCreate(ctx, dev, &desc, &graph) == ZE_RESULT_SUCCESS) return true;
        if (graph) api->pfnDestroy(graph);
        graph = nullptr;
        return false;
    }
#ifdef _WIN32
    bool restore_mapped(const fs::path& path, ze_graph_handle_t& graph) {
        HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER size{};
        HANDLE mapping = nullptr;
        if (GetFileSizeEx(file, &size) && size.QuadPart > 0 && size.QuadPart <= (1LL << 30))
            mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        if (!mapping) return false;
        std::unique_ptr<const void, Unmap> view(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(mapping);
        if (!view) return false;
        native_views.push_back(std::move(view));
        if (create_native(static_cast<const uint8_t*>(native_views.back().get()), static_cast<size_t>(size.QuadPart), graph)) {
            std::fprintf(stderr, "strata dflash2: mapped %lld native graph bytes\n", size.QuadPart);
            return true;
        }
        native_views.pop_back();
        return false;
    }
#endif
    bool restore_native(const fs::path& path, ze_graph_handle_t& graph) {
#ifdef _WIN32
        const char* mapped = std::getenv("STRATA_DF2_NPU_MAPPED_CACHE");
        if (mapped && std::strcmp(mapped, "1") == 0 && restore_mapped(path, graph)) return true;
#endif
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        if (size <= 0 || size > (1LL << 30)) return false;
        std::unique_ptr<uint8_t, AlignedDelete> data(static_cast<uint8_t*>(::operator new(static_cast<size_t>(size), std::align_val_t(4096))));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(data.get()), size)) return false;
        if (!create_native(data.get(), static_cast<size_t>(size), graph)) return false;
        native_images.push_back(std::move(data));
        return true;
    }
    void save_native(const fs::path& path, ze_graph_handle_t graph) {
        size_t size = 0;
        if (api->pfnGetNativeBinary(graph, &size, nullptr) != ZE_RESULT_SUCCESS || !size || size > (1ULL << 30)) return;
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        if (ec) return;  // A read-only distribution still works.
        Bytes data(size);
        if (api->pfnGetNativeBinary(graph, &size, data.data()) != ZE_RESULT_SUCCESS) return;
        const fs::path temp = path.string() + "." + std::to_string(std::random_device{}()) + ".tmp";
        std::ofstream out(temp, std::ios::binary);
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(size));
        out.close();
        if (out) fs::rename(temp, path, ec);
        if (!out || ec) fs::remove(temp, ec);
    }
    void build(size_t id, const fs::path& dir, const std::string& name, std::map<std::string, Port> inputs, Port output) {
        Bytes ir;
        append(ir, props.compilerVersion);
        append(ir, uint32_t{2});
        append_file(ir, dir / (name + ".xml"));
        append_file(ir, dir / (name + ".bin"));
        ze_graph_desc_t desc{ZE_STRUCTURE_TYPE_GRAPH_DESC, nullptr, ZE_GRAPH_FORMAT_NGRAPH_LITE, ir.size(), ir.data(), ""};
        auto& gr = graphs[id];
        const auto start = std::chrono::steady_clock::now();
        uint8_t digest[32];
        sha256_hash(digest, ir.data(), ir.size());
        const auto cache_file = dir / ".cache" / cache_device / (hex(digest, sizeof digest) + ".blob");
        const bool cached = restore_native(cache_file, gr);
        if (!cached) {
            check(api->pfnCreate(ctx, dev, &desc, &gr), "compile " + name);
            save_native(cache_file, gr);
        }
        std::fprintf(stderr, "strata dflash2: NPU %s %s in %.0f ms\n", name.c_str(), cached ? "cached" : "compiled",
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count());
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
    ze_command_list_handle_t create_list(bool turbo) {
        ze_command_queue_desc_t q{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
        q.ordinal = queue_ordinal;
#ifdef ZE_COMMAND_QUEUE_NPU_EXT_NAME
        ze_command_queue_desc_npu_ext_t hint{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC_NPU_EXT, nullptr, true};
        if (turbo) q.pNext = &hint;
#endif
        ze_command_list_handle_t result = nullptr;
        check(ze.zeCommandListCreateImmediate(ctx, dev, &q, &result), "immediate command list");
        return result;
    }
    void execute_block() {
        static const bool detailed = std::getenv("STRATA_TOKEN_PHASE_DETAIL") != nullptr;
        using Clock = std::chrono::steady_clock;
        const auto commands = block_turbo ? create_list(true) : list;
        try {
            for (size_t i = 1; i <= block_graphs; ++i) {
                const auto start = detailed ? Clock::now() : Clock::time_point{};
                check(api->pfnAppendGraphExecute(commands, graphs[i], nullptr, nullptr, 0, nullptr), "execute block");
                const auto submitted = detailed ? Clock::now() : Clock::time_point{};
                check(ze.zeCommandListHostSynchronize(commands, UINT64_MAX), "synchronize block");
                if (detailed) {
                    const auto completed = Clock::now();
                    trace_phase("block_submit", start, submitted);
                    trace_phase("block_fence", submitted, completed);
                }
            }
        } catch (...) {
            if (block_turbo) ze.zeCommandListDestroy(commands);
            throw;
        }
        if (block_turbo) check(ze.zeCommandListDestroy(commands), "release candidate turbo queue");
    }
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
    void init(const fs::path& dir, const fs::path& pack, int64_t max_context) {
        const auto manifest = nlohmann::json::parse(std::ifstream(dir / "manifest.json"));
        const bool fused = manifest.at("format") == 2 && manifest.value("layout", "") == "fused";
        const bool split = manifest.at("format") == 1 && manifest.value("layout", "split") == "split";
        const auto capacity = manifest.at("ring").get<int64_t>();
        if (capacity < rows || capacity > full_ring || (split && capacity != full_ring))
            throw std::runtime_error("invalid NPU context capacity");
        if (capacity < full_ring && max_context > capacity)
            throw std::runtime_error("--max-context exceeds this NPU graph's context capacity");
        ring = static_cast<size_t>(capacity);
        if ((!split && !fused) || manifest.at("layers") != 5 ||
            manifest.at("block") != rows || manifest.at("pack_sha256") != pack_hash(pack))
            throw std::runtime_error("NPU manifest does not match this DFlash2 pack");
        const double theta = manifest.at("rope_theta").get<double>();
        if (!std::isfinite(theta) || theta <= 0) throw std::runtime_error("invalid NPU rope_theta");
        for (int i = 0; i < 64; ++i) frequency[i] = std::pow(theta, -static_cast<double>(i)/64);
        if (const char* path = std::getenv("STRATA_DF2_NPU_TRACE"); path && *path) {
            trace_dir = path;
            if (!fs::create_directory(trace_dir)) throw std::runtime_error("NPU trace needs a new directory");
            trace.open(trace_dir / "trace.txt");
            if (!trace) throw std::runtime_error("cannot create NPU trace index");
        }
        open();
#ifdef STRATA_NPU_BLOCK_CONTROL
        control.load();
#endif
        tags.assign(ring, -1);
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
        auto inputs = common;
        inputs["mask"] = {mask,rows*(ring+rows),half};
        for (size_t l = 0; l < 5; ++l) {
            const auto suffix = fused ? std::to_string(l) : "";
            inputs["keys" + suffix] = {cache[2*l],ring*width,half};
            inputs["values" + suffix] = {cache[2*l+1],ring*width,half};
            if (fused) continue;
            inputs["hidden"] = {hidden[l%2],rows*2560,fp};
            build(1+l, dir, "layer" + std::to_string(l), inputs, {hidden[(l+1)%2],rows*2560,fp});
        }
        if (fused) {
            block_graphs = 1;
            inputs["hidden"] = {hidden[0],rows*2560,fp};
            build(1, dir, "block", inputs, {hidden[1],rows*2560,fp});
            const char* warm = std::getenv("STRATA_DF2_NPU_WARM_BLOCK");
            if (warm && std::strcmp(warm, "1") == 0) {
                const auto start = std::chrono::steady_clock::now();
                execute_block();
                std::fprintf(stderr, "strata dflash2: warmed fused NPU block in %.2f ms\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count());
            }
        }
    }
};

NpuDflash2::NpuDflash2(const std::string& dir, const std::string& pack, int64_t max_context) : impl_(std::make_unique<Impl>()) { impl_->init(dir, pack, max_context); }
NpuDflash2::~NpuDflash2() = default;
float* NpuDflash2::taps() { return impl_->tap; }
float* NpuDflash2::embeddings() { return impl_->hidden[0]; }
void NpuDflash2::commit(int64_t first, int count) {
    if (first < 0 || first > INT32_MAX - rows || count < 1 || count > rows) throw std::runtime_error("invalid NPU commit range");
    auto& s = *impl_;
    if (s.ring < full_ring && first + count > static_cast<int64_t>(s.ring))
        throw std::runtime_error("commit exceeds NPU graph context capacity");
    std::fill(s.tap + count*12800, s.tap + rows*12800, 0.f);
    s.positions(first);
    s.run(0);
    s.sync();
    for (int r = 0; r < count; ++r) {
        const size_t slot = (first + r) % s.ring;
        for (size_t p = 0; p < s.cache.size(); ++p) {
            std::memcpy(s.cache[p] + slot*width, s.updates + (p*rows+r)*width, width*sizeof(uint16_t));
        }
        s.tags[slot] = first+r;
    }
    if (s.trace.is_open()) {
        const auto name = std::to_string(++s.record) + "-taps.f32";
        s.trace_binary(name, s.tap, count*12800);
        s.trace << "commit " << first << ' ' << count << ' ' << name << std::endl;
        if (!s.trace) throw std::runtime_error("cannot write NPU trace index");
    }
}
const float* NpuDflash2::block(int64_t pos) {
    if (pos < 0 || pos > INT32_MAX - rows) throw std::runtime_error("invalid NPU block position");
    auto& s = *impl_;
    const auto ring = s.ring;
    if (ring < full_ring && pos > static_cast<int64_t>(ring))
        throw std::runtime_error("block exceeds NPU graph context capacity");
    s.positions(pos);
    for (int r = 0; r < rows; ++r) {
        auto* mask = s.mask + r*(ring+rows);
        for (size_t i = 0; i < ring; ++i) {
            const int64_t p = s.tags[i];
            mask[i] = (p >= 0 && p < pos && pos+r-p < window) ? 0 : 0xfbff;  // -65504
        }
        std::fill(mask+ring, mask+ring+rows, uint16_t{0});
    }
    std::string prefix;
    if (s.trace.is_open()) {
        prefix = std::to_string(++s.record);
        s.trace_binary(prefix + "-embeddings.f32", s.hidden[0], rows*2560);
    }
#ifdef STRATA_NPU_BLOCK_CONTROL
    s.control.run(pos, s.hidden[0], s.hidden[1], [&] { s.execute_block(); });
#else
    s.execute_block();
#endif
    if (!std::all_of(s.hidden[1], s.hidden[1]+rows*2560, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Intel NPU returned non-finite DFlash2 hidden rows");
    if (s.trace.is_open()) {
        s.trace_binary(prefix + "-expected.f32", s.hidden[1], rows*2560);
        s.trace << "block " << pos << ' ' << prefix << "-embeddings.f32 " << prefix << "-replayed.f32" << std::endl;
        if (!s.trace) throw std::runtime_error("cannot write NPU trace index");
    }
    return s.hidden[1];
}
int64_t NpuDflash2::missing(int64_t first, int64_t end) const {
    int64_t count = 0;
    for (auto pos = first; pos < end; ++pos) {
        if (impl_->tags[pos % impl_->ring] != pos) ++count;
    }
    return count;
}
void NpuDflash2::rewind(int64_t prefix) {
    if (impl_->trace.is_open()) impl_->trace << "rewind " << prefix << std::endl;
    for (auto& tag : impl_->tags) if (tag >= prefix) tag = -1;
}
}  // namespace strata::draft
