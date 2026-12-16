// Sanity check for metal-cpp. Compiles the kernel and prints the device name
// and the pipeline's SIMD width and max threads per threadgroup.

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

namespace {

std::string read_file(const std::string &path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Error paths just exit
int die(const char *what, const NS::Error *err) {
    std::fprintf(stderr, "%s%s%s\n", what, err != nullptr ? ": " : "",
                 err != nullptr ? err->localizedDescription()->utf8String() : "");
    return 1;
}

NS::String *ns(const char *s) { return NS::String::string(s, NS::UTF8StringEncoding); }

} // namespace

int main() {
    NS::AutoreleasePool *pool = NS::AutoreleasePool::alloc()->init();

    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    if (device == nullptr) {
        return die("no Metal device", nullptr);
    }
    std::printf("device: %s\n", device->name()->utf8String());

    const std::string path = std::string(QWEN4_KERNEL_DIR) + "/vec_add.metal";
    const std::string source = read_file(path);
    if (source.empty()) {
        return die(("cannot read " + path).c_str(), nullptr);
    }

    NS::Error *err = nullptr;
    MTL::Library *lib = device->newLibrary(ns(source.c_str()), nullptr, &err);
    if (lib == nullptr) {
        return die("compiling vec_add.metal", err);
    }
    MTL::Function *fn = lib->newFunction(ns("vec_add"));
    if (fn == nullptr) {
        return die("no function vec_add in the library", nullptr);
    }
    MTL::ComputePipelineState *pso = device->newComputePipelineState(fn, &err);
    if (pso == nullptr) {
        return die("building the vec_add pipeline", err);
    }

    std::printf("pipeline vec_add: SIMD width %lu, max threads per threadgroup %lu\n",
                static_cast<unsigned long>(pso->threadExecutionWidth()),
                static_cast<unsigned long>(pso->maxTotalThreadsPerThreadgroup()));

    pso->release();
    fn->release();
    lib->release();
    device->release();
    pool->release();
    return 0;
}