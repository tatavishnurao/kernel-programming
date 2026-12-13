// FP32 row-wise softmax: three_pass, online_2pass, warp_row and onepass_reg against a float4 copy ceiling. An all -inf row outputs zeros.
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

void check_cuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s:%d: %s failed: %s\n",
                     file, line, expression, cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CUDA_CHECK(expr) check_cuda((expr), #expr, __FILE__, __LINE__)

constexpr int THREADS = 256;
constexpr int WARPS_PER_BLOCK = 4;

struct MS {
    float m;
    float s;
};

// Online softmax: s = sum exp(x - m), rescaled by exp(old_m - new_m) when m grows; (m, s) partials merge associatively.
__device__ __forceinline__ void ms_push(MS& a, float x) {
    if (x == -INFINITY) return;
    if (x > a.m) {
        a.s = a.s * expf(a.m - x) + 1.0f;
        a.m = x;
    } else {
        a.s += expf(x - a.m);
    }
}

__device__ __forceinline__ MS ms_combine(MS a, MS b) {
    const float m = fmaxf(a.m, b.m);
    if (m == -INFINITY) return {-INFINITY, 0.0f};
    return {m, a.s * expf(a.m - m) + b.s * expf(b.m - m)};
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ MS warp_ms(MS a) {
    for (int o = 16; o; o >>= 1) {
        MS b;
        b.m = __shfl_xor_sync(0xffffffffu, a.m, o);
        b.s = __shfl_xor_sync(0xffffffffu, a.s, o);
        a = ms_combine(a, b);
    }
    return a;
}

// Reduction order is fixed by THREADS, not the grid, so a row's result is batch invariant.
__device__ __forceinline__ float block_max(float v) {
    __shared__ float part[THREADS / 32];
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = part[0];
    for (int i = 1; i < THREADS / 32; i++) r = fmaxf(r, part[i]);
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[THREADS / 32];
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = part[0];
    for (int i = 1; i < THREADS / 32; i++) r += part[i];
    __syncthreads();
    return r;
}

__device__ __forceinline__ MS block_ms(MS a) {
    __shared__ MS part[THREADS / 32];
    a = warp_ms(a);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = a;
    __syncthreads();
    MS r = part[0];
    for (int i = 1; i < THREADS / 32; i++) r = ms_combine(r, part[i]);
    __syncthreads();
    return r;
}

template <bool VEC, typename F>
__device__ __forceinline__ void read_row(const float* xr, int width, int start, int stride, F f) {
    if constexpr (VEC) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const int n4 = width >> 2;
        for (int i = start; i < n4; i += stride) {
            const float4 v = x4[i];
            f(v.x); f(v.y); f(v.z); f(v.w);
        }
    } else {
        for (int i = start; i < width; i += stride) f(xr[i]);
    }
}

template <bool VEC, typename F>
__device__ __forceinline__ void write_row(const float* xr, float* yr, int width,
                                          int start, int stride, F f) {
    if constexpr (VEC) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float4* y4 = reinterpret_cast<float4*>(yr);
        const int n4 = width >> 2;
        for (int i = start; i < n4; i += stride) {
            float4 v = x4[i];
            v.x = f(v.x); v.y = f(v.y); v.z = f(v.z); v.w = f(v.w);
            y4[i] = v;
        }
    } else {
        for (int i = start; i < width; i += stride) yr[i] = f(xr[i]);
    }
}

__global__ void copy_float4(const float4* __restrict__ x, float4* __restrict__ y, size_t n4) {
    const size_t step = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += step) y[i] = x[i];
}

template <bool VEC>
__global__ void softmax_three_pass(const float* __restrict__ x, float* __restrict__ y, int width) {
    const size_t off = size_t(blockIdx.x) * width;
    const float* xr = x + off;
    float* yr = y + off;

    float m = -INFINITY;
    read_row<VEC>(xr, width, threadIdx.x, THREADS, [&](float v) { m = fmaxf(m, v); });
    m = block_max(m);

    const float mm = (m == -INFINITY) ? 0.0f : m;
    float s = 0.0f;
    read_row<VEC>(xr, width, threadIdx.x, THREADS, [&](float v) { s += expf(v - mm); });
    s = block_sum(s);

    const float inv = (s > 0.0f) ? 1.0f / s : 0.0f;
    write_row<VEC>(xr, yr, width, threadIdx.x, THREADS,
                   [&](float v) { return expf(v - mm) * inv; });
}

template <bool VEC>
__global__ void softmax_online(const float* __restrict__ x, float* __restrict__ y, int width) {
    const size_t off = size_t(blockIdx.x) * width;
    const float* xr = x + off;
    float* yr = y + off;

    MS a = {-INFINITY, 0.0f};
    read_row<VEC>(xr, width, threadIdx.x, THREADS, [&](float v) { ms_push(a, v); });
    a = block_ms(a);

    const float mm = (a.m == -INFINITY) ? 0.0f : a.m;
    const float inv = (a.s > 0.0f) ? 1.0f / a.s : 0.0f;
    write_row<VEC>(xr, yr, width, threadIdx.x, THREADS,
                   [&](float v) { return expf(v - mm) * inv; });
}

template <bool VEC>
__global__ void softmax_warp_row(const float* __restrict__ x, float* __restrict__ y,
                                 int rows, int width) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    if (row >= rows) return;

    const size_t off = size_t(row) * width;
    const float* xr = x + off;
    float* yr = y + off;

    MS a = {-INFINITY, 0.0f};
    read_row<VEC>(xr, width, lane, 32, [&](float v) { ms_push(a, v); });
    a = warp_ms(a);

    const float mm = (a.m == -INFINITY) ? 0.0f : a.m;
    const float inv = (a.s > 0.0f) ? 1.0f / a.s : 0.0f;
    write_row<VEC>(xr, yr, width, lane, 32, [&](float v) { return expf(v - mm) * inv; });
}

template <int ITEMS>
__global__ void softmax_reg(const float* __restrict__ x, float* __restrict__ y, int width) {
    const size_t off = size_t(blockIdx.x) * width;
    const float4* x4 = reinterpret_cast<const float4*>(x + off);
    float4* y4 = reinterpret_cast<float4*>(y + off);
    const int n4 = width >> 2;

    float4 v[ITEMS];
    float m = -INFINITY;
#pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        const int i = threadIdx.x + k * THREADS;
        if (i < n4) {
            v[k] = x4[i];
            m = fmaxf(m, fmaxf(fmaxf(v[k].x, v[k].y), fmaxf(v[k].z, v[k].w)));
        } else {
            v[k] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        }
    }
    m = block_max(m);

    const float mm = (m == -INFINITY) ? 0.0f : m;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        v[k].x = expf(v[k].x - mm);
        v[k].y = expf(v[k].y - mm);
        v[k].z = expf(v[k].z - mm);
        v[k].w = expf(v[k].w - mm);
        s += (v[k].x + v[k].y) + (v[k].z + v[k].w);
    }
    s = block_sum(s);

    const float inv = (s > 0.0f) ? 1.0f / s : 0.0f;
#pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        const int i = threadIdx.x + k * THREADS;
        if (i < n4) {
            v[k].x *= inv; v[k].y *= inv; v[k].z *= inv; v[k].w *= inv;
            y4[i] = v[k];
        }
    }
}

enum Variant { CEIL, THREE, ONLINE, WARP, REG, NUM_VARIANTS };
const char* const NAMES[NUM_VARIANTS] = {
    "copy_ceiling", "three_pass", "online_2pass", "warp_row", "onepass_reg"};

int reg_items(int width) {
    if (width % 4 != 0) return 0;
    for (int items : {1, 2, 4, 8}) {
        if (width <= THREADS * 4 * items) return items;
    }
    return 0;
}

bool supported(Variant v, int width) { return v != REG || reg_items(width) > 0; }

const void* kernel_ptr(Variant v, int width) {
    const bool vec = (width % 4 == 0);
    switch (v) {
        case CEIL:   return (const void*)copy_float4;
        case THREE:  return vec ? (const void*)softmax_three_pass<true> : (const void*)softmax_three_pass<false>;
        case ONLINE: return vec ? (const void*)softmax_online<true> : (const void*)softmax_online<false>;
        case WARP:   return vec ? (const void*)softmax_warp_row<true> : (const void*)softmax_warp_row<false>;
        case REG:
            switch (reg_items(width)) {
                case 1: return (const void*)softmax_reg<1>;
                case 2: return (const void*)softmax_reg<2>;
                case 4: return (const void*)softmax_reg<4>;
                case 8: return (const void*)softmax_reg<8>;
            }
            return nullptr;
        default: return nullptr;
    }
}

void launch(Variant v, const float* x, float* y, int rows, int width) {
    const bool vec = (width % 4 == 0);
    switch (v) {
        case CEIL: {
            const size_t n4 = size_t(rows) * width / 4;
            const size_t want = (n4 + THREADS - 1) / THREADS;
            const int blocks = int(std::min<size_t>(want, size_t(1) << 24));
            copy_float4<<<blocks, THREADS>>>(reinterpret_cast<const float4*>(x),
                                             reinterpret_cast<float4*>(y), n4);
            break;
        }
        case THREE:
            if (vec) softmax_three_pass<true><<<rows, THREADS>>>(x, y, width);
            else     softmax_three_pass<false><<<rows, THREADS>>>(x, y, width);
            break;
        case ONLINE:
            if (vec) softmax_online<true><<<rows, THREADS>>>(x, y, width);
            else     softmax_online<false><<<rows, THREADS>>>(x, y, width);
            break;
        case WARP: {
            const int blocks = (rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
            if (vec) softmax_warp_row<true><<<blocks, WARPS_PER_BLOCK * 32>>>(x, y, rows, width);
            else     softmax_warp_row<false><<<blocks, WARPS_PER_BLOCK * 32>>>(x, y, rows, width);
            break;
        }
        case REG:
            switch (reg_items(width)) {
                case 1: softmax_reg<1><<<rows, THREADS>>>(x, y, width); break;
                case 2: softmax_reg<2><<<rows, THREADS>>>(x, y, width); break;
                case 4: softmax_reg<4><<<rows, THREADS>>>(x, y, width); break;
                case 8: softmax_reg<8><<<rows, THREADS>>>(x, y, width); break;
            }
            break;
        default: break;
    }
}

void fill_input(std::vector<float>& x, int rows, int width, const std::string& dist, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < width; c++) {
            float v;
            if (dist == "normal") {
                v = nd(rng);
            } else if (dist == "large") {
                v = 1000.0f + 5.0f * nd(rng);
            } else if (dist == "equal") {
                v = 5.0f;
            } else {
                if (r % 7 == 0)      v = -INFINITY;
                else if (r % 5 == 1) v = (c == width / 2) ? nd(rng) : -INFINITY;
                else                 v = (ud(rng) < 0.25f) ? -INFINITY : nd(rng);
            }
            x[size_t(r) * width + c] = v;
        }
    }
}

struct Stats {
    double max_abs = 0, max_rel = 0, max_sum_dev = 0;
    long bad = 0, nonfinite = 0;
    bool ok() const { return bad == 0 && nonfinite == 0 && max_sum_dev <= 1e-5; }
};

Stats check_output(const std::vector<float>& x, const std::vector<float>& y, int rows, int width) {
    Stats st;
    std::vector<double> ref(width);
    for (int r = 0; r < rows; r++) {
        const float* xr = x.data() + size_t(r) * width;
        const float* yr = y.data() + size_t(r) * width;
        double m = -INFINITY;
        for (int c = 0; c < width; c++) m = std::max(m, double(xr[c]));
        double s = 0;
        if (m != -INFINITY) {
            for (int c = 0; c < width; c++) { ref[c] = std::exp(double(xr[c]) - m); s += ref[c]; }
            for (int c = 0; c < width; c++) ref[c] /= s;
        } else {
            std::fill(ref.begin(), ref.end(), 0.0);
        }
        double sum = 0;
        for (int c = 0; c < width; c++) {
            const double got = yr[c];
            if (!std::isfinite(got)) { st.nonfinite++; continue; }
            const double err = std::fabs(got - ref[c]);
            if (err > 4e-6 * ref[c] + 1e-9) st.bad++;
            st.max_abs = std::max(st.max_abs, err);
            if (ref[c] > 1e-30) st.max_rel = std::max(st.max_rel, err / ref[c]);
            sum += got;
        }
        st.max_sum_dev = std::max(st.max_sum_dev, std::fabs(sum - (m == -INFINITY ? 0.0 : 1.0)));
    }
    return st;
}

struct Result {
    bool ok = false;
    bool batch_ok = true;
    Stats st;
};

Result verify(Variant v, const float* d_x, float* d_y, float* d_y1,
              const std::vector<float>& h_x, std::vector<float>& h_y, int rows, int width) {
    Result res;
    const size_t n = size_t(rows) * width;
    CUDA_CHECK(cudaMemset(d_y, 0xFF, n * sizeof(float)));
    launch(v, d_x, d_y, rows, width);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, n * sizeof(float), cudaMemcpyDeviceToHost));

    if (v == CEIL) {
        const size_t copied = (n / 4) * 4;
        res.ok = std::memcmp(h_x.data(), h_y.data(), copied * sizeof(float)) == 0;
        return res;
    }

    res.st = check_output(h_x, h_y, rows, width);

    std::vector<int> probes = {0, rows / 2, rows - 1};
    probes.erase(std::unique(probes.begin(), probes.end()), probes.end());
    std::vector<float> one(width);
    for (int r : probes) {
        CUDA_CHECK(cudaMemset(d_y1, 0xFF, size_t(width) * sizeof(float)));
        launch(v, d_x + size_t(r) * width, d_y1, 1, width);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(one.data(), d_y1, size_t(width) * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(one.data(), h_y.data() + size_t(r) * width, size_t(width) * sizeof(float)) != 0)
            res.batch_ok = false;
    }
    res.ok = res.st.ok() && res.batch_ok;
    return res;
}

float time_variant(Variant v, const float* x, float* y, int rows, int width,
                   int warmup, int iters, int repeats) {
    for (int i = 0; i < warmup; i++) launch(v, x, y, rows, width);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    std::vector<float> t;
    for (int r = 0; r < repeats; r++) {
        CUDA_CHECK(cudaEventRecord(a));
        for (int i = 0; i < iters; i++) launch(v, x, y, rows, width);
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        t.push_back(ms / iters);
    }
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int run_self_test(int max_width, unsigned seed) {
    const int rows = 37;
    const int all_widths[] = {1, 2, 3, 5, 31, 32, 33, 127, 128, 129, 255, 1000,
                              1023, 1024, 1025, 4095, 4096, 4097, 8192, 32768};
    const char* dists[] = {"normal", "large", "equal", "neginf"};
    int failures = 0, cases = 0;

    for (int width : all_widths) {
        if (width > max_width) continue;
        const size_t n = size_t(rows) * width;
        std::vector<float> h_x(n), h_y(n);
        float *d_x, *d_y, *d_y1;
        CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y1, size_t(width) * sizeof(float)));

        for (const char* dist : dists) {
            fill_input(h_x, rows, width, dist, seed);
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
            std::printf("width=%-6d dist=%-7s", width, dist);
            for (int v = THREE; v < NUM_VARIANTS; v++) {
                if (!supported(Variant(v), width)) { std::printf("  %s n/a", NAMES[v]); continue; }
                Result r = verify(Variant(v), d_x, d_y, d_y1, h_x, h_y, rows, width);
                cases++;
                if (!r.ok) {
                    failures++;
                    std::printf("  %s FAIL(bad=%ld nonfinite=%ld sum_dev=%.2e batch=%s)", NAMES[v],
                                r.st.bad, r.st.nonfinite, r.st.max_sum_dev, r.batch_ok ? "ok" : "DIFF");
                } else {
                    std::printf("  %s ok", NAMES[v]);
                }
            }
            std::printf("\n");
        }
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_y1));
    }
    std::printf("self-test: %d cases, %d failures\n", cases, failures);
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    int rows = 4096, width = 4096, iters = 50, repeats = 7, warmup = 5, max_width = 32768;
    double peak_gbs = 230.0;
    unsigned seed = 1234;
    std::string variant = "all", dist = "normal";
    bool profile = false, self_test = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--profile") { profile = true; continue; }
        if (a == "--self-test") { self_test = true; continue; }
        if (i + 1 >= argc) { std::fprintf(stderr, "missing argument for %s\n", a.c_str()); return 1; }
        const char* val = argv[++i];
        if (a == "--rows") rows = std::atoi(val);
        else if (a == "--width") width = std::atoi(val);
        else if (a == "--iters") iters = std::atoi(val);
        else if (a == "--repeats") repeats = std::atoi(val);
        else if (a == "--warmup") warmup = std::atoi(val);
        else if (a == "--variant") variant = val;
        else if (a == "--dist") dist = val;
        else if (a == "--peak-gbs") peak_gbs = std::atof(val);
        else if (a == "--max-width") max_width = std::atoi(val);
        else if (a == "--seed") seed = unsigned(std::atoi(val));
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }

    int selected = -1;
    if (variant != "all") {
        for (int v = 0; v < NUM_VARIANTS; v++) if (variant == NAMES[v]) selected = v;
        if (selected < 0) { std::fprintf(stderr, "unknown variant %s\n", variant.c_str()); return 1; }
    }
    if (rows < 1 || rows > (1 << 24) || width < 1 || width > (1 << 24) ||
        iters < 1 || repeats < 1 || warmup < 0 || peak_gbs <= 0 ||
        (dist != "normal" && dist != "large" && dist != "equal" && dist != "neginf") ||
        (profile && selected < 0)) {
        std::fprintf(stderr, "invalid configuration (--profile needs --variant <name>)\n");
        return 1;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device: %s  sm_%d%d  SMs %d  L2 %.0f MiB\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount, prop.l2CacheSize / 1048576.0);

    if (self_test) return run_self_test(max_width, seed);

    const size_t n = size_t(rows) * width;
    const double ideal_bytes = 2.0 * double(n) * sizeof(float);
    const double ws = ideal_bytes;
    const double l2 = double(prop.l2CacheSize);
    const char* regime = ws < l2 ? "L2-resident" : (ws < 2 * l2 ? "L2 edge" : "DRAM");
    std::printf("shape: rows=%d width=%d dist=%s  row=%.1f KiB  in+out=%.1f MiB  regime=%s\n",
                rows, width, dist.c_str(), width * 4 / 1024.0, ws / 1048576.0, regime);
    std::printf("floor: %.0f B / %.1f GB/s = %.3f ms  (peak from --peak-gbs; the measured copy below is the real ceiling)\n",
                ideal_bytes, peak_gbs, ideal_bytes / (peak_gbs * 1e9) * 1e3);

    std::vector<float> h_x(n), h_y(n);
    fill_input(h_x, rows, width, dist, seed);
    float *d_x, *d_y, *d_y1;
    CUDA_CHECK(cudaMalloc(&d_x, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y1, size_t(width) * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    int failures = 0;

    if (profile) {
        const Variant v = Variant(selected);
        if (!supported(v, width)) { std::fprintf(stderr, "%s does not support width %d\n", NAMES[v], width); return 1; }
        Result r = verify(v, d_x, d_y, d_y1, h_x, h_y, rows, width);
        std::printf("verify %s: %s\n", NAMES[v], r.ok ? "PASS" : "FAIL");
        for (int i = 0; i < 3; i++) launch(v, d_x, d_y, rows, width);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStart());
        for (int i = 0; i < 3; i++) launch(v, d_x, d_y, rows, width);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());
        return r.ok ? 0 : 1;
    }

    const float ceil_ms = time_variant(CEIL, d_x, d_y, rows, width, warmup, iters, repeats);

    std::printf("\n%-14s %5s %6s %9s %11s %12s  %s\n",
                "variant", "regs", "local", "ms", "GB/s(ideal)", "% of ceiling", "verify");
    for (int v = 0; v < NUM_VARIANTS; v++) {
        if (selected >= 0 && v != selected && v != CEIL) continue;
        if (!supported(Variant(v), width)) {
            std::printf("%-14s %5s %6s %9s %11s %12s  n/a (needs width %% 4 == 0 and <= 8192)\n",
                        NAMES[v], "-", "-", "-", "-", "-");
            continue;
        }
        cudaFuncAttributes attr;
        CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel_ptr(Variant(v), width)));

        Result r = verify(Variant(v), d_x, d_y, d_y1, h_x, h_y, rows, width);
        const float ms = (v == CEIL) ? ceil_ms : time_variant(Variant(v), d_x, d_y, rows, width, warmup, iters, repeats);
        const size_t copied = (n / 4) * 4;  // whole float4s only, as copy_float4 moves them
        const double bytes = (v == CEIL) ? 2.0 * double(copied) * sizeof(float) : ideal_bytes;
        const double gbs = bytes / (double(ms) * 1e-3) / 1e9;

        char note[160];
        if (v == CEIL) {
            std::snprintf(note, sizeof note, "%s", r.ok ? "PASS (bitwise copy)" : "FAIL");
        } else {
            std::snprintf(note, sizeof note, "%s  maxabs=%.1e maxrel=%.1e sumdev=%.1e batch=%s",
                          r.ok ? "PASS" : "FAIL", r.st.max_abs, r.st.max_rel, r.st.max_sum_dev,
                          r.batch_ok ? "bit-identical" : "DIFFERS");
        }
        if (!r.ok) failures++;
        std::printf("%-14s %5d %5zuB %9.4f %11.1f %11.1f%%  %s\n", NAMES[v], attr.numRegs,
                    attr.localSizeBytes, ms, gbs, 100.0 * ceil_ms / ms, note);
    }
    std::printf("\nlocal > 0 means register spills. Compare dram__bytes_read.sum per variant with ncu (see PROFILE).\n");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_y1));
    return failures ? 1 : 0;
}