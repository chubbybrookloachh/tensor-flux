// router_core.h — routing primitives shared bit-for-bit by the CPU and CUDA
// backends (internal; not installed).
#pragma once
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#  define TR_HD static __host__ __device__ __forceinline__
#else
#  define TR_HD static inline
#endif

#define TR_SALT 0xA24BAED4963EE407ull

TR_HD uint32_t tr_f2u(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    uint32_t u; memcpy(&u, &f, 4); return u;
#endif
}
TR_HD float tr_u2f(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f; memcpy(&f, &u, 4); return f;
#endif
}

TR_HD uint64_t tr_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
TR_HD uint64_t tr_rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

// Hash a tensor row and check it for NaN/Inf in one pass. Four independent
// lanes keep the multiply chains short. Bit-exact on host and device.
TR_HD uint64_t tr_hash_row(const float* row, int64_t dim, int* corrupt) {
    const uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
    uint64_t h[4] = {P1, P2, P1 ^ P2, P1 + P2};
    int bad = 0;
    int64_t i = 0;
    for (; i + 4 <= dim; i += 4) {
        for (int l = 0; l < 4; ++l) {
            uint32_t w = tr_f2u(row[i + l]);
            bad |= (w & 0x7F800000u) == 0x7F800000u;
            h[l] = tr_rotl(h[l] ^ (uint64_t(w) * P2), 31) * P1;
        }
    }
    for (; i < dim; ++i) {
        uint32_t w = tr_f2u(row[i]);
        bad |= (w & 0x7F800000u) == 0x7F800000u;
        h[0] = tr_rotl(h[0] ^ (uint64_t(w) * P2), 31) * P1;
    }
    *corrupt = bad;
    uint64_t r = tr_rotl(h[0], 1) + tr_rotl(h[1], 7) + tr_rotl(h[2], 12) + tr_rotl(h[3], 18);
    return tr_mix64(r ^ uint64_t(dim));
}

TR_HD uint32_t tr_slot(uint64_t key, uint32_t slots) {
    return uint32_t(tr_mix64(key ^ TR_SALT) % slots);
}

// Decode a table entry and apply the obstacle / reachability / deadline filters.
TR_HD int32_t tr_classify(uint64_t entry, float deadline, float* latency) {
    const uint32_t cls = uint32_t(entry >> 48) & 0xFFu;
    const float lat = tr_u2f(uint32_t(entry));
    if (cls == 1) { *latency = tr_u2f(0x7FC00000u); return 1; }  // obstacle
    if (cls != 0) { *latency = tr_u2f(0x7FC00000u); return 2; }  // unreachable
    *latency = lat;
    if (deadline > 0.0f && lat > deadline) return 3;               // late
    return 0;
}
