// tensor_router.cpp — CPU backend and dispatch for libtensor_router.
#include "tensor_router.h"
#include "router_core.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
#include "router_lut.inc"  // generated: TR_LUT, TR_LUT_SLOTS, TR_LUT_ROUTABLE
}

#ifdef TR_WITH_CUDA
extern "C" int tr_cuda_route(const uint64_t* lut, uint32_t slots, const float* tensors, int64_t batch,
                             int64_t dim, const uint64_t* keys, const float* deadlines, int32_t* status_out,
                             float* latency_out, float* sink_out, int64_t* accepted);
#endif

namespace {

// Work below this many floats stays on one CPU thread.
constexpr int64_t kParallelThreshold = 1 << 15;
// Work at or above this many floats is offered to the GPU when built with CUDA.
[[maybe_unused]] constexpr int64_t kGpuThreshold = 1 << 22;

[[maybe_unused]] bool env_is(const char* name, const char* value) {
    const char* v = std::getenv(name);
    return v && std::strcmp(v, value) == 0;
}

unsigned thread_count(int64_t work) {
    if (work < kParallelThreshold) return 1;
    unsigned n = std::thread::hardware_concurrency();
    if (const char* v = std::getenv("TR_NUM_THREADS")) n = unsigned(std::max(1, std::atoi(v)));
    n = std::max(1u, std::min(n, 32u));
    return unsigned(std::min<int64_t>(n, std::max<int64_t>(1, work / kParallelThreshold)));
}

// Routes rows [lo, hi); accumulates ROUTED rows into acc (length dim) if non-null.
int64_t route_range(const float* tensors, int64_t lo, int64_t hi, int64_t dim, const uint64_t* keys,
                    const float* deadlines, int32_t* status_out, float* latency_out, double* acc) {
    int64_t routed = 0;
    for (int64_t i = lo; i < hi; ++i) {
        const float* row = tensors ? tensors + i * dim : nullptr;
        int corrupt = 0;
        uint64_t key;
        if (keys) {
            key = keys[i];
            if (row) tr_hash_row(row, dim, &corrupt);  // NaN/Inf scan only
        } else {
            key = row ? tr_hash_row(row, dim, &corrupt) : 0;
        }
        float lat;
        const float dl = deadlines ? deadlines[i] : 0.0f;
        int32_t st = tr_classify(TR_LUT[tr_slot(key, TR_LUT_SLOTS)], dl, &lat);
        if (corrupt) { st = TR_DROP_CORRUPT; lat = NAN; }
        status_out[i] = st;
        if (latency_out) latency_out[i] = (st == TR_ROUTED || st == TR_DROP_LATE) ? lat : NAN;
        if (st == TR_ROUTED) {
            ++routed;
            if (acc) for (int64_t j = 0; j < dim; ++j) acc[j] += row[j];
        }
    }
    return routed;
}

int64_t route_cpu(const float* tensors, int64_t batch, int64_t dim, const uint64_t* keys,
                  const float* deadlines, int32_t* status_out, float* latency_out, float* sink_out) {
    const bool want_sink = sink_out && dim > 0;
    const unsigned nt = thread_count(batch * std::max<int64_t>(dim, 1));
    std::vector<std::vector<double>> acc(nt, std::vector<double>(want_sink ? size_t(dim) : 0, 0.0));
    std::vector<int64_t> routed(nt, 0);

    auto work = [&](unsigned t) {
        const int64_t lo = batch * t / nt, hi = batch * (t + 1) / nt;
        routed[t] = route_range(tensors, lo, hi, dim, keys, deadlines, status_out, latency_out,
                                want_sink ? acc[t].data() : nullptr);
    };
    if (nt == 1) {
        work(0);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt - 1);
        for (unsigned t = 1; t < nt; ++t) pool.emplace_back(work, t);
        work(0);
        for (auto& th : pool) th.join();
    }

    int64_t total = 0;
    for (int64_t r : routed) total += r;
    if (want_sink) {
        for (int64_t j = 0; j < dim; ++j) {
            double s = 0;
            for (unsigned t = 0; t < nt; ++t) s += acc[t][size_t(j)];
            sink_out[j] = float(s);
        }
    }
    return total;
}

}  // namespace

extern "C" {

TR_API int64_t route_tensor_batch(const float* tensors, int64_t batch, int64_t dim, const uint64_t* keys,
                                  const float* deadlines, int32_t* status_out, float* latency_out,
                                  float* sink_out) {
    if (batch < 0 || dim < 0 || (batch > 0 && !status_out) || (dim > 0 && batch > 0 && !tensors))
        return TR_ERR_ARGS;
    if (batch == 0) {
        if (sink_out) std::fill(sink_out, sink_out + dim, 0.0f);
        return 0;
    }
#ifdef TR_WITH_CUDA
    if (!env_is("TR_BACKEND", "cpu") && batch * std::max<int64_t>(dim, 1) >= kGpuThreshold) {
        int64_t accepted = 0;
        if (tr_cuda_route(TR_LUT, TR_LUT_SLOTS, tensors, batch, dim, keys, deadlines, status_out, latency_out,
                          sink_out, &accepted) == 0)
            return accepted;
        if (env_is("TR_BACKEND", "cuda")) return TR_ERR_BACKEND;  // fall back to CPU otherwise
    }
#endif
    return route_cpu(tensors, batch, dim, keys, deadlines, status_out, latency_out, sink_out);
}

TR_API void route_tensor_info(int64_t* slots, int64_t* routable, int32_t* backend) {
    if (slots) *slots = TR_LUT_SLOTS;
    if (routable) *routable = TR_LUT_ROUTABLE;
#ifdef TR_WITH_CUDA
    if (backend) *backend = 1;
#else
    if (backend) *backend = 0;
#endif
}

TR_API const char* route_tensor_version(void) {
#ifdef TR_WITH_CUDA
    return "tensor_router 1.0 (cpu+cuda)";
#else
    return "tensor_router 1.0 (cpu)";
#endif
}

}  // extern "C"
