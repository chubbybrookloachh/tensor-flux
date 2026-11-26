#!/usr/bin/env python3
"""Kiểm tra libtensor_router.so: tính đúng, tính độc lập, API kín, và tốc độ định tuyến.

    python3 test_router.py [đường_dẫn/libtensor_router.so]
"""
import ctypes as C
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_PATH = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "libtensor_router.so"))

ROUTED, DROP_OBSTACLE, DROP_UNREACHABLE, DROP_LATE, DROP_CORRUPT = range(5)
NAMES = ["ROUTED", "DROP_OBSTACLE", "DROP_UNREACHABLE", "DROP_LATE", "DROP_CORRUPT"]
EXPECTED_EXPORTS = {"route_tensor_batch", "route_tensor_info", "route_tensor_version"}


def load(path):
    lib = C.CDLL(path)
    f = lib.route_tensor_batch
    f.restype = C.c_int64
    f.argtypes = [C.c_void_p, C.c_int64, C.c_int64, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]
    lib.route_tensor_info.restype = None
    lib.route_tensor_info.argtypes = [C.POINTER(C.c_int64), C.POINTER(C.c_int64), C.POINTER(C.c_int32)]
    lib.route_tensor_version.restype = C.c_char_p
    return lib


def ptr(a):
    return None if a is None else a.ctypes.data


def route(lib, tensors, keys=None, deadlines=None, want_latency=True, want_sink=True):
    """Gọi route_tensor_batch; trả về (số_đã_định_tuyến, status, latency, sink)."""
    if tensors is None:
        batch, dim = len(keys), 0
    else:
        tensors = np.ascontiguousarray(tensors, dtype=np.float32)
        batch, dim = tensors.shape
    if keys is not None:
        keys = np.ascontiguousarray(keys, dtype=np.uint64)
    if deadlines is not None:
        deadlines = np.ascontiguousarray(deadlines, dtype=np.float32)
    status = np.empty(batch, np.int32)
    latency = np.empty(batch, np.float32) if want_latency else None
    sink = np.empty(dim, np.float32) if (want_sink and dim) else None
    n = lib.route_tensor_batch(ptr(tensors), batch, dim, ptr(keys), ptr(deadlines),
                               ptr(status), ptr(latency), ptr(sink))
    return n, status, latency, sink


# ----------------------------------------------------------------------------
failures = 0


def check(cond, msg):
    global failures
    print(("  [OK]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        failures += 1


def test_api_surface():
    print("1. API công khai (chỉ C-API, không lộ ký hiệu nội bộ)")
    cmd = ["nm", "-gU"] if platform.system() == "Darwin" else ["nm", "-D", "--defined-only"]
    out = subprocess.run(cmd + [LIB_PATH], capture_output=True, text=True, check=True).stdout
    syms = {line.split()[-1].lstrip("_") for line in out.splitlines()
            if len(line.split()) >= 3 and line.split()[1] in ("T", "D", "R", "B", "S")}
    check(syms == EXPECTED_EXPORTS, f"ký hiệu xuất ra = {sorted(syms)}")
    check(not any("LUT" in s or "lut" in s for s in syms), "bảng tra cứu không được xuất ra ngoài")


def test_standalone():
    print("2. Thư viện chạy độc lập (thư mục tạm, không có output_field.bin / mã nguồn)")
    with tempfile.TemporaryDirectory() as d:
        so = os.path.join(d, "libtensor_router.so")
        shutil.copy2(LIB_PATH, so)
        probe = (
            "import ctypes as C, numpy as np, os\n"
            "assert not os.path.exists('output_field.bin')\n"
            f"lib = C.CDLL({so!r})\n"
            "lib.route_tensor_batch.restype = C.c_int64\n"
            "k = np.arange(10000, dtype=np.uint64); s = np.empty(10000, np.int32)\n"
            "n = lib.route_tensor_batch(None, C.c_int64(10000), C.c_int64(0), C.c_void_p(k.ctypes.data),"
            " None, C.c_void_p(s.ctypes.data), None, None)\n"
            "print(n, int(s.sum()))\n"
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DYLD_", "LD_"))}
        r = subprocess.run([sys.executable, "-c", probe], cwd=d, capture_output=True, text=True, env=env)
        check(r.returncode == 0, f"tiến trình con chạy được (rc={r.returncode}) {r.stderr.strip()[-200:]}")
        if r.returncode == 0:
            n_sub, sum_sub = map(int, r.stdout.split())
            n_here, st, _, _ = route(LIB, None, keys=np.arange(10000, dtype=np.uint64), want_sink=False)
            check(n_sub == n_here and sum_sub == int(st.sum()), "kết quả giống hệt bản chạy trong thư mục dự án")
    deps = subprocess.run(["otool", "-L", LIB_PATH] if platform.system() == "Darwin" else ["ldd", LIB_PATH],
                          capture_output=True, text=True).stdout
    print("     phụ thuộc động:", " | ".join(l.strip().split(" (")[0] for l in deps.splitlines()[1:]))


def test_correctness():
    print("3. Tính đúng")
    slots, routable, backend = C.c_int64(), C.c_int64(), C.c_int32()
    LIB.route_tensor_info(C.byref(slots), C.byref(routable), C.byref(backend))
    print(f"     {LIB.route_tensor_version().decode()}: slots={slots.value}, routable={routable.value}, "
          f"backend={'CUDA' if backend.value else 'CPU'}")
    obstacle_frac = 1 - routable.value / slots.value

    rng = np.random.default_rng(7)
    x = rng.standard_normal((200_000, 64), dtype=np.float32)
    n, st, lat, sink = route(LIB, x)
    counts = np.bincount(st, minlength=5)
    print("     phân bố:", ", ".join(f"{NAMES[i]}={counts[i]}" for i in range(5) if counts[i]))
    check(n == counts[ROUTED], "giá trị trả về = số mục ROUTED")
    check(abs(counts[DROP_OBSTACLE] / len(st) - obstacle_frac) < 0.005,
          f"tỉ lệ rơi vào vật cản {counts[DROP_OBSTACLE] / len(st):.4f} ≈ tỉ lệ ô mask=0 {obstacle_frac:.4f}")
    ref = x[st == ROUTED].astype(np.float64).sum(axis=0)
    check(np.allclose(sink, ref, rtol=1e-5, atol=1e-3), "sink_out = tổng các tensor đã hội tụ về điểm đích")
    check(np.all(np.isfinite(lat[st == ROUTED])) and np.all(lat[st == ROUTED] >= 0), "latency hợp lệ cho mục ROUTED")
    check(np.all(np.isnan(lat[st == DROP_OBSTACLE])), "latency = NaN cho mục bị lọc")

    n2, st2, lat2, sink2 = route(LIB, x)
    check(np.array_equal(st, st2) and np.array_equal(sink, sink2), "tất định: cùng đầu vào → cùng kết quả")

    # Lô nhỏ (đơn luồng) phải cho kết quả giống lô lớn (đa luồng).
    st_small = np.concatenate([route(LIB, x[i:min(i + 256, 20_000)], want_sink=False)[1]
                               for i in range(0, 20_000, 256)])
    check(np.array_equal(st_small, st[:20_000]), "đơn luồng và đa luồng cho cùng status")

    # Gói lỗi: NaN / Inf bị loại, không làm bẩn sink.
    y = x[:1000].copy()
    y[3, 5] = np.nan
    y[17, 0] = np.inf
    n3, st3, _, sink3 = route(LIB, y)
    check(st3[3] == DROP_CORRUPT and st3[17] == DROP_CORRUPT, "tensor chứa NaN/Inf → DROP_CORRUPT")
    check(np.all(np.isfinite(sink3)), "sink không bị nhiễm NaN/Inf")

    # Gói trễ: deadline nhỏ hơn latency của tuyến → DROP_LATE.
    keys = np.arange(100_000, dtype=np.uint64)
    _, st_k, lat_k, _ = route(LIB, None, keys=keys)
    ok = st_k == ROUTED
    med = float(np.median(lat_k[ok]))
    _, st_d, lat_d, _ = route(LIB, None, keys=keys, deadlines=np.full(len(keys), med, np.float32))
    expect_late = ok & (lat_k > med)
    check(np.array_equal(st_d == DROP_LATE, expect_late), f"deadline={med:.2f}: DROP_LATE đúng với latency > deadline")
    check(np.array_equal(st_d[~ok], st_k[~ok]), "deadline không ảnh hưởng mục đã bị lọc vật cản")

    # Lỗi tham số.
    s = np.empty(1, np.int32)
    check(LIB.route_tensor_batch(None, -1, 0, None, None, ptr(s), None, None) == -1, "batch âm → TR_ERR_ARGS")
    check(LIB.route_tensor_batch(None, 4, 8, None, None, ptr(s), None, None) == -1, "tensors NULL với dim>0 → TR_ERR_ARGS")


def bench(label, fn, items, nbytes, reps=7):
    fn()  # khởi động
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    t = float(np.median(ts))
    gbs = f"{nbytes / t / 1e9:6.2f} GB/s" if nbytes else "       -  "
    print(f"     {label:<34} {t * 1e3:8.2f} ms  {items / t / 1e6:8.2f} M mục/s  {gbs}")


def test_speed():
    print("4. Tốc độ định tuyến (trung vị của 7 lần)")
    rng = np.random.default_rng(1)
    for batch, dim in [(1_000_000, 0), (65_536, 128), (16_384, 1024), (1_024, 4096)]:
        if dim == 0:
            keys = rng.integers(0, 2**63, batch, dtype=np.uint64)
            st = np.empty(batch, np.int32)
            bench(f"{batch:>9,} khóa (chỉ định tuyến)",
                  lambda: LIB.route_tensor_batch(None, batch, 0, ptr(keys), None, ptr(st), None, None),
                  batch, keys.nbytes)
        else:
            x = rng.standard_normal((batch, dim), dtype=np.float32)
            st = np.empty(batch, np.int32)
            lat = np.empty(batch, np.float32)
            sink = np.empty(dim, np.float32)
            bench(f"{batch:>9,} × {dim:<5} tensor (hash+sink)",
                  lambda: LIB.route_tensor_batch(ptr(x), batch, dim, None, None, ptr(st), ptr(lat), ptr(sink)),
                  batch, x.nbytes)


if __name__ == "__main__":
    if not os.path.exists(LIB_PATH):
        sys.exit(f"không tìm thấy {LIB_PATH} — chạy `make` trước")
    LIB = load(LIB_PATH)
    test_api_surface()
    test_standalone()
    test_correctness()
    test_speed()
    print("\nKẾT QUẢ:", "TẤT CẢ ĐẠT" if failures == 0 else f"{failures} KIỂM TRA THẤT BẠI")
    sys.exit(1 if failures else 0)
