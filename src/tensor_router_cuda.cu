// tensor_router_cuda.cu — CUDA backend for libtensor_router.
// Built only when nvcc is available (make CUDA=1). Uses the same router_core.h
// primitives as the CPU path, so results are bit-identical except for the
// summation order of sink_out (both accumulate in double).
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>

#include "router_core.h"

namespace {

uint64_t* g_lut = nullptr;
std::once_flag g_lut_once;
cudaError_t g_lut_err = cudaSuccess;

__global__ void classify_kernel(const uint64_t* __restrict__ lut, uint32_t slots, const float* __restrict__ tensors,
                                int64_t batch, int64_t dim, const uint64_t* __restrict__ keys,
                                const float* __restrict__ deadlines, int32_t* __restrict__ status,
                                float* __restrict__ latency, unsigned long long* __restrict__ accepted) {
    for (int64_t i = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; i < batch; i += int64_t(gridDim.x) * blockDim.x) {
        const float* row = tensors ? tensors + i * dim : nullptr;
        int corrupt = 0;
        uint64_t key;
        if (keys) {
            key = keys[i];
            if (row) tr_hash_row(row, dim, &corrupt);
        } else {
            key = row ? tr_hash_row(row, dim, &corrupt) : 0;
        }
        float lat;
        int32_t st = tr_classify(lut[tr_slot(key, slots)], deadlines ? deadlines[i] : 0.0f, &lat);
        if (corrupt) { st = 4; lat = __int_as_float(0x7FC00000); }
        status[i] = st;
        if (latency) latency[i] = (st == 0 || st == 3) ? lat : __int_as_float(0x7FC00000);
        if (st == 0) atomicAdd(accepted, 1ull);
    }
}

// One thread per column; consecutive threads read consecutive floats of a row.
__global__ void sink_kernel(const float* __restrict__ tensors, int64_t batch, int64_t dim,
                            const int32_t* __restrict__ status, float* __restrict__ sink) {
    for (int64_t j = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; j < dim; j += int64_t(gridDim.x) * blockDim.x) {
        double s = 0.0;
        for (int64_t i = 0; i < batch; ++i)
            if (status[i] == 0) s += tensors[i * dim + j];
        sink[j] = float(s);
    }
}

struct DevBuf {
    void* p = nullptr;
    ~DevBuf() { if (p) cudaFree(p); }
    cudaError_t alloc(size_t n) { return n ? cudaMalloc(&p, n) : cudaSuccess; }
};

#define TR_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return int(e_); } while (0)

}  // namespace

extern "C" int tr_cuda_route(const uint64_t* lut, uint32_t slots, const float* tensors, int64_t batch, int64_t dim,
                             const uint64_t* keys, const float* deadlines, int32_t* status_out, float* latency_out,
                             float* sink_out, int64_t* accepted) {
    std::call_once(g_lut_once, [&] {
        g_lut_err = cudaMalloc(&g_lut, size_t(slots) * sizeof(uint64_t));
        if (g_lut_err == cudaSuccess)
            g_lut_err = cudaMemcpy(g_lut, lut, size_t(slots) * sizeof(uint64_t), cudaMemcpyHostToDevice);
    });
    TR_CK(g_lut_err);

    const size_t nf = size_t(batch) * size_t(dim);
    DevBuf d_t, d_k, d_dl, d_st, d_lat, d_sink, d_acc;
    TR_CK(d_t.alloc(tensors ? nf * sizeof(float) : 0));
    TR_CK(d_k.alloc(keys ? size_t(batch) * sizeof(uint64_t) : 0));
    TR_CK(d_dl.alloc(deadlines ? size_t(batch) * sizeof(float) : 0));
    TR_CK(d_st.alloc(size_t(batch) * sizeof(int32_t)));
    TR_CK(d_lat.alloc(latency_out ? size_t(batch) * sizeof(float) : 0));
    TR_CK(d_sink.alloc(sink_out && dim ? size_t(dim) * sizeof(float) : 0));
    TR_CK(d_acc.alloc(sizeof(unsigned long long)));

    if (tensors) TR_CK(cudaMemcpy(d_t.p, tensors, nf * sizeof(float), cudaMemcpyHostToDevice));
    if (keys) TR_CK(cudaMemcpy(d_k.p, keys, size_t(batch) * sizeof(uint64_t), cudaMemcpyHostToDevice));
    if (deadlines) TR_CK(cudaMemcpy(d_dl.p, deadlines, size_t(batch) * sizeof(float), cudaMemcpyHostToDevice));
    TR_CK(cudaMemset(d_acc.p, 0, sizeof(unsigned long long)));

    const int threads = 256;
    const int blocks = int((batch + threads - 1) / threads < 65535 ? (batch + threads - 1) / threads : 65535);
    classify_kernel<<<blocks, threads>>>(g_lut, slots, (const float*)d_t.p, batch, dim, (const uint64_t*)d_k.p,
                                         (const float*)d_dl.p, (int32_t*)d_st.p, (float*)d_lat.p,
                                         (unsigned long long*)d_acc.p);
    TR_CK(cudaGetLastError());
    if (sink_out && dim) {
        const int sblocks = int((dim + threads - 1) / threads < 65535 ? (dim + threads - 1) / threads : 65535);
        sink_kernel<<<sblocks, threads>>>((const float*)d_t.p, batch, dim, (const int32_t*)d_st.p, (float*)d_sink.p);
        TR_CK(cudaGetLastError());
    }

    unsigned long long acc = 0;
    TR_CK(cudaMemcpy(&acc, d_acc.p, sizeof acc, cudaMemcpyDeviceToHost));
    TR_CK(cudaMemcpy(status_out, d_st.p, size_t(batch) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (latency_out) TR_CK(cudaMemcpy(latency_out, d_lat.p, size_t(batch) * sizeof(float), cudaMemcpyDeviceToHost));
    if (sink_out && dim) TR_CK(cudaMemcpy(sink_out, d_sink.p, size_t(dim) * sizeof(float), cudaMemcpyDeviceToHost));
    *accepted = int64_t(acc);
    return 0;
}
