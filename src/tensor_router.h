/* tensor_router.h — public C API of libtensor_router.
 *
 * The routing table is compiled into the library (generated from
 * output_field.bin at build time), so the library needs no data files at run
 * time and exposes no grid coordinates: callers only see a status, a latency
 * (route cost) and the accumulated sink tensor.
 */
#ifndef TENSOR_ROUTER_H
#define TENSOR_ROUTER_H

#include <stdint.h>

#if defined(_WIN32)
#  define TR_API __declspec(dllexport)
#else
#  define TR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Per-item status written to status_out. */
enum {
    TR_ROUTED           = 0, /* reached the sink; included in sink_out              */
    TR_DROP_OBSTACLE    = 1, /* entry slot maps into an obstacle (mask = 0) cell    */
    TR_DROP_UNREACHABLE = 2, /* fluid pocket sealed off from the sink               */
    TR_DROP_LATE        = 3, /* route latency exceeds the item's deadline           */
    TR_DROP_CORRUPT     = 4  /* tensor contains NaN or Inf                          */
};

/* Error codes (negative return values). */
enum {
    TR_ERR_ARGS    = -1, /* NULL required pointer or negative size */
    TR_ERR_BACKEND = -2  /* GPU backend failed and CPU fallback disabled */
};

/* Route a batch of `batch` tensors, each a contiguous row of `dim` float32.
 *
 *   tensors     [batch*dim]  row-major; may be NULL only if dim == 0
 *   keys        [batch]      routing keys; NULL = derive from tensor contents
 *   deadlines   [batch]      latency budget per item; NULL or <= 0 = no limit
 *   status_out  [batch]      required, one of TR_ROUTED / TR_DROP_*
 *   latency_out [batch]      optional; route cost for ROUTED/LATE, NaN otherwise
 *   sink_out    [dim]        optional; overwritten with the sum of ROUTED rows
 *
 * Returns the number of ROUTED items, or a negative TR_ERR_* code.
 * Thread-safe: the table is read-only and no global state is mutated.
 */
TR_API int64_t route_tensor_batch(const float* tensors, int64_t batch, int64_t dim,
                                  const uint64_t* keys, const float* deadlines,
                                  int32_t* status_out, float* latency_out, float* sink_out);

/* Table summary: number of slots, routable slots, active backend (0 CPU, 1 CUDA). */
TR_API void route_tensor_info(int64_t* slots, int64_t* routable, int32_t* backend);

/* Version / build string. */
TR_API const char* route_tensor_version(void);

#ifdef __cplusplus
}
#endif
#endif /* TENSOR_ROUTER_H */
