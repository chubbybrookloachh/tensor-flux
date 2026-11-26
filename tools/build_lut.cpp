// build_lut.cpp — offline generator for libtensor_router.
//
// Reads output_field.bin (format "DIPSBX01") directly and turns the converged
// 64^3 flow field into a static lookup table that is compiled into the library.
// The fluid simulation is never re-run: only the stored velocity, vorticity and
// mask arrays are used.
//
//   build_lut <output_field.bin> <out.inc> [--slice X3] [--target i1,i2,i3]
//             [--beta B] [--seed S] [--expect-lon DEG]
//
// File layout (little endian, verified against the data):
//   char[8] magic "DIPSBX01"; int32 n1, n2, n3, steps; double t, param, nu
//   uint8  mask[n3][n2][n1]          1 = fluid, 0 = obstacle
//   double u1[n3][n2][n1], u2[...], u3[...], w2[...]   (w2 = vorticity omega_2)
//
// What the table contains (per *slot*, slots are a seeded permutation of cells,
// so the shipped table carries no grid coordinates):
//   latency (float, flow-weighted shortest-path cost to the sink),
//   hops (uint16), class (0 routable, 1 obstacle, 2 unreachable fluid pocket).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <vector>

namespace {

struct Field {
    int n1 = 0, n2 = 0, n3 = 0, steps = 0;
    double t = 0, param = 0, nu = 0;
    std::vector<uint8_t> mask;
    std::vector<double> u1, u2, u3, w2;
    uint64_t file_hash = 0;
    size_t idx(int i1, int i2, int i3) const { return (size_t(i3) * n2 + i2) * n1 + i1; }
    size_t cells() const { return size_t(n1) * n2 * n3; }
};

[[noreturn]] void die(const char* msg) {
    std::fprintf(stderr, "build_lut: %s\n", msg);
    std::exit(1);
}

uint64_t fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

Field read_field(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) die("cannot open field file");
    std::vector<uint8_t> buf;
    uint8_t chunk[1 << 16];
    size_t got;
    while ((got = std::fread(chunk, 1, sizeof chunk, f)) > 0) buf.insert(buf.end(), chunk, chunk + got);
    std::fclose(f);
    if (buf.size() < 48 || std::memcmp(buf.data(), "DIPSBX01", 8) != 0) die("bad magic (expected DIPSBX01)");

    Field F;
    int32_t dims[4];
    std::memcpy(dims, buf.data() + 8, 16);
    F.n1 = dims[0]; F.n2 = dims[1]; F.n3 = dims[2]; F.steps = dims[3];
    std::memcpy(&F.t, buf.data() + 24, 8);
    std::memcpy(&F.param, buf.data() + 32, 8);
    std::memcpy(&F.nu, buf.data() + 40, 8);
    if (F.n1 <= 2 || F.n2 <= 2 || F.n3 <= 2 || F.n1 > 1024 || F.n2 > 1024 || F.n3 > 1024) die("bad grid dims");
    const size_t N = F.cells();
    if (buf.size() != 48 + N + 4 * N * sizeof(double)) die("file size does not match header dims");

    F.mask.assign(buf.begin() + 48, buf.begin() + 48 + N);
    auto load = [&](std::vector<double>& v, int k) {
        v.resize(N);
        std::memcpy(v.data(), buf.data() + 48 + N + size_t(k) * N * sizeof(double), N * sizeof(double));
    };
    load(F.u1, 0); load(F.u2, 1); load(F.u3, 2); load(F.w2, 3);
    for (size_t i = 0; i < N; ++i) {
        if (F.mask[i] > 1) die("mask contains values other than 0/1");
        if (!std::isfinite(F.u1[i]) || !std::isfinite(F.u2[i]) || !std::isfinite(F.u3[i])) die("non-finite velocity");
    }
    F.file_hash = fnv1a(buf.data(), buf.size());
    return F;
}

// Angle on the zodiac wheel drawn over the slice plot: centre (0.5, 0.5),
// x2 grows downward in the image, Taurus (45 deg) at the top. Measured from the
// sector labels in ket_qua_sao.png: lon = screen_angle - 45.
double wheel_longitude(double x1, double x2) {
    double th = std::atan2(-(x2 - 0.5), x1 - 0.5) * 180.0 / M_PI;
    double lon = std::fmod(th - 45.0 + 720.0, 360.0);
    return lon;
}

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <output_field.bin> <out.inc> [--slice X3] [--target i1,i2,i3] "
                             "[--beta B] [--seed S] [--expect-lon DEG]\n", argv[0]);
        return 2;
    }
    double slice_x3 = 0.25, beta = 2.0, expect_lon = 219.3;
    uint64_t seed = 0x7E25F10Bull;
    int ti1 = -1, ti2 = -1, ti3 = -1;
    for (int a = 3; a < argc; ++a) {
        std::string s = argv[a];
        auto next = [&]() -> const char* { if (a + 1 >= argc) die("missing option value"); return argv[++a]; };
        if (s == "--slice") slice_x3 = std::atof(next());
        else if (s == "--beta") beta = std::atof(next());
        else if (s == "--seed") seed = std::strtoull(next(), nullptr, 0);
        else if (s == "--expect-lon") expect_lon = std::atof(next());
        else if (s == "--target") { if (std::sscanf(next(), "%d,%d,%d", &ti1, &ti2, &ti3) != 3) die("--target i1,i2,i3"); }
        else die("unknown option");
    }

    Field F = read_field(argv[1]);
    const size_t N = F.cells();
    size_t n_fluid = 0;
    for (uint8_t m : F.mask) n_fluid += m;
    std::fprintf(stderr, "field: %dx%dx%d, steps=%d, t=%.4f, nu=%g, fluid=%zu, obstacle=%zu\n",
                 F.n1, F.n2, F.n3, F.steps, F.t, F.nu, n_fluid, N - n_fluid);

    // ---- 1. Locate the sink (the yellow circle) ------------------------------
    // The figure's legend defines the circle as "where red and blue (omega_2 > 0
    // and < 0) press closest together": the pair of adjacent fluid cells in the
    // x3 = slice plane with opposite-sign omega_2 and the largest jump.
    std::vector<size_t> sink;
    if (ti1 >= 0) {
        if (ti1 >= F.n1 || ti2 < 0 || ti2 >= F.n2 || ti3 < 0 || ti3 >= F.n3) die("--target out of range");
        if (!F.mask[F.idx(ti1, ti2, ti3)]) die("--target lies inside an obstacle");
        sink.push_back(F.idx(ti1, ti2, ti3));
    } else {
        const int k3 = int(std::lround(slice_x3 * F.n3)) % F.n3;
        double best = -1; size_t ba = 0, bb = 0;
        for (int i2 = 0; i2 < F.n2; ++i2)
            for (int i1 = 0; i1 < F.n1; ++i1) {
                size_t a = F.idx(i1, i2, k3);
                if (!F.mask[a]) continue;
                size_t nb[2] = {F.idx((i1 + 1) % F.n1, i2, k3), F.idx(i1, (i2 + 1) % F.n2, k3)};
                for (size_t b : nb) {
                    if (!F.mask[b] || F.w2[a] * F.w2[b] >= 0) continue;
                    double jump = std::fabs(F.w2[a] - F.w2[b]);
                    if (jump > best) { best = jump; ba = a; bb = b; }
                }
            }
        if (best < 0) die("no opposite-sign vorticity pair found in slice");
        sink = {ba, bb};
        std::fprintf(stderr, "sink criterion: max opposite-sign |d omega_2| = %.2f in slice x3=%.3f\n", best, slice_x3);
    }
    double cx1 = 0, cx2 = 0, cx3 = 0;
    for (size_t c : sink) {
        int i1 = int(c % F.n1), i2 = int((c / F.n1) % F.n2), i3 = int(c / (size_t(F.n1) * F.n2));
        std::fprintf(stderr, "  sink cell i1=%d i2=%d i3=%d  omega_2=%+.2f\n", i1, i2, i3, F.w2[c]);
        cx1 += double(i1) / F.n1; cx2 += double(i2) / F.n2; cx3 += double(i3) / F.n3;
    }
    cx1 /= sink.size(); cx2 /= sink.size(); cx3 /= sink.size();
    const double lon = wheel_longitude(cx1, cx2);
    std::fprintf(stderr, "  sink centre x1=%.4f x2=%.4f x3=%.4f, wheel longitude %.1f deg (expected %.1f)\n",
                 cx1, cx2, cx3, lon, expect_lon);
    double dlon = std::fabs(std::remainder(lon - expect_lon, 360.0));
    if (dlon > 3.0) std::fprintf(stderr, "  WARNING: sink longitude differs from expected by %.1f deg\n", dlon);

    // ---- 2. Flow-weighted shortest paths to the sink -------------------------
    // Moving from cell a to a face neighbour b along unit axis e costs
    //   exp(-beta * (u_face . e) / |u|max)
    // so going with the flow is cheap and against it expensive. Obstacles are
    // walls (no edges). The domain is periodic. Dijkstra runs on the reversed
    // graph from the sink, giving each cell its cost and hop count to the sink.
    double umax = 0;
    for (size_t i = 0; i < N; ++i)
        umax = std::max(umax, std::sqrt(F.u1[i] * F.u1[i] + F.u2[i] * F.u2[i] + F.u3[i] * F.u3[i]));
    if (umax <= 0) umax = 1;

    auto neighbour = [&](size_t c, int dir) -> size_t {
        int i1 = int(c % F.n1), i2 = int((c / F.n1) % F.n2), i3 = int(c / (size_t(F.n1) * F.n2));
        switch (dir) {
            case 0: i1 = (i1 + 1) % F.n1; break;
            case 1: i1 = (i1 + F.n1 - 1) % F.n1; break;
            case 2: i2 = (i2 + 1) % F.n2; break;
            case 3: i2 = (i2 + F.n2 - 1) % F.n2; break;
            case 4: i3 = (i3 + 1) % F.n3; break;
            default: i3 = (i3 + F.n3 - 1) % F.n3; break;
        }
        return F.idx(i1, i2, i3);
    };
    auto edge_cost = [&](size_t a, size_t b, int dir) -> double {  // a -> b, b = neighbour(a, dir)
        const std::vector<double>* comp[3] = {&F.u1, &F.u2, &F.u3};
        int axis = dir / 2;
        double sgn = (dir % 2 == 0) ? 1.0 : -1.0;
        double uf = 0.5 * ((*comp[axis])[a] + (*comp[axis])[b]) * sgn;
        return std::exp(-beta * uf / umax);
    };

    const double INF = std::numeric_limits<double>::infinity();
    std::vector<double> dist(N, INF);
    std::vector<uint32_t> hops(N, 0);
    std::vector<int32_t> next_hop(N, -1);
    using QE = std::pair<double, size_t>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
    for (size_t s : sink) { dist[s] = 0; pq.push({0.0, s}); }
    while (!pq.empty()) {
        auto [d, b] = pq.top(); pq.pop();
        if (d > dist[b]) continue;
        for (int dir = 0; dir < 6; ++dir) {
            size_t a = neighbour(b, dir);          // a is a predecessor of b
            if (!F.mask[a]) continue;
            int back = dir ^ 1;                    // direction from a to b
            double nd = d + edge_cost(a, b, back);
            if (nd < dist[a]) { dist[a] = nd; hops[a] = hops[b] + 1; next_hop[a] = int32_t(b); pq.push({nd, a}); }
        }
    }

    // ---- 3. Self-check: every routable cell converges on the sink -----------
    size_t routable = 0, unreachable = 0;
    uint32_t max_hops = 0;
    double max_lat = 0;
    std::vector<uint8_t> is_sink(N, 0);
    for (size_t s : sink) is_sink[s] = 1;
    for (size_t c = 0; c < N; ++c) {
        if (!F.mask[c]) continue;
        if (!std::isfinite(dist[c])) { ++unreachable; continue; }
        ++routable;
        max_hops = std::max(max_hops, hops[c]);
        max_lat = std::max(max_lat, dist[c]);
        size_t cur = c; uint32_t steps = 0;
        while (!is_sink[cur]) {
            if (next_hop[cur] < 0 || ++steps > hops[c]) die("self-check failed: route does not converge");
            cur = size_t(next_hop[cur]);
        }
    }
    if (max_hops > 0xFFFF) die("hop count overflows uint16");
    std::fprintf(stderr, "routes: routable=%zu unreachable=%zu max_hops=%u max_latency=%.3f (all converge: OK)\n",
                 routable, unreachable, max_hops, max_lat);

    // ---- 4. Emit the slot table ---------------------------------------------
    // Slot s holds the entry of cell perm[s]; the permutation is a seeded
    // Fisher-Yates shuffle, so table order says nothing about grid position.
    std::vector<uint32_t> perm(N);
    for (size_t i = 0; i < N; ++i) perm[i] = uint32_t(i);
    uint64_t st = seed;
    for (size_t i = N - 1; i > 0; --i) std::swap(perm[i], perm[splitmix64(st) % (i + 1)]);

    FILE* out = std::fopen(argv[2], "w");
    if (!out) die("cannot write output");
    std::fprintf(out,
                 "// Generated by tools/build_lut.cpp from output_field.bin - do not edit.\n"
                 "// source fnv1a64=0x%016llx  steps=%d  nu=%g  beta=%g\n"
                 "#define TR_LUT_SLOTS %zuu\n#define TR_LUT_ROUTABLE %zuu\n"
                 "#define TR_LUT_SOURCE_HASH 0x%016llxull\n"
                 "static const uint64_t TR_LUT[TR_LUT_SLOTS] = {\n",
                 (unsigned long long)F.file_hash, F.steps, F.nu, beta, N, routable,
                 (unsigned long long)F.file_hash);
    for (size_t s = 0; s < N; ++s) {
        size_t c = perm[s];
        uint64_t cls = !F.mask[c] ? 1 : (!std::isfinite(dist[c]) ? 2 : 0);
        float lat = cls == 0 ? float(dist[c]) : 0.0f;
        uint32_t lb; std::memcpy(&lb, &lat, 4);
        uint64_t e = uint64_t(lb) | (uint64_t(cls == 0 ? hops[c] : 0) << 32) | (cls << 48);
        std::fprintf(out, "0x%llx,%s", (unsigned long long)e, (s % 8 == 7) ? "\n" : "");
    }
    std::fprintf(out, "};\n");
    std::fclose(out);
    std::fprintf(stderr, "wrote %s (%zu slots)\n", argv[2], N);
    return 0;
}
