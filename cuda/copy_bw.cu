// GPU memory bandwidth benchmark.
// Build: nvcc -O3 -arch=sm_89 -o build/copy_bw cuda/copy_bw.cu -lnvidia-ml
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <nvml.h>
#include <nvtx3/nvToolsExt.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define GS(i, n) for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < (n); i += (size_t)gridDim.x * blockDim.x)

template <int U>
__global__ void copy_k(const uint4* __restrict__ in, uint4* __restrict__ out, size_t n) {
  const size_t s = (size_t)gridDim.x * blockDim.x;
  for (size_t b = blockIdx.x * (size_t)blockDim.x + threadIdx.x; b < n; b += s * U) {
    uint4 r[U];
#pragma unroll
    for (int u = 0; u < U; u++) if (b + u * s < n) r[u] = in[b + u * s];
#pragma unroll
    for (int u = 0; u < U; u++) if (b + u * s < n) out[b + u * s] = r[u];
  }
}
__global__ void read_k(const uint4* __restrict__ in, size_t n, unsigned* sink) {
  unsigned a = 0; GS(i, n) { uint4 v = in[i]; a ^= v.x ^ v.y ^ v.z ^ v.w; }
  if (a == 0x9e3779b9u) *sink = a;  // Keep the loads observable.
}
__global__ void write_k(uint4* __restrict__ out, size_t n) { GS(i, n) { unsigned v = (unsigned)i; out[i] = make_uint4(v, v, v, v); } }
__global__ void fill(unsigned* p, size_t n) { GS(i, n) p[i] = (unsigned)i * 2654435761u; }
__global__ void diff(const unsigned* a, const unsigned* b, size_t n, unsigned long long* bad) {
  unsigned long long c = 0; GS(i, n) c += a[i] != b[i]; if (c) atomicAdd(bad, c);
}

struct Stat { double med, p95, cv; };  // us per launch; cv in %
template <class F> Stat bench(F f, int reps, cudaEvent_t a, cudaEvent_t b, int warm = 10, int runs = 100) {
  for (int i = 0; i < warm; i++) f();
  std::vector<float> t(runs);
  for (float& ms : t) {
    CK(cudaEventRecord(a)); for (int r = 0; r < reps; r++) f(); CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b)); ms /= reps;
  }
  double mean = 0, sq = 0;
  for (float x : t) mean += x; mean /= runs;
  for (float x : t) sq += (x - mean) * (x - mean);
  std::sort(t.begin(), t.end());
  return { t[runs / 2] * 1e3, t[runs * 95 / 100] * 1e3, 100.0 * std::sqrt(sq / runs) / mean };
}
static double gbps(double bytes, double us) { return bytes / (us * 1e3); }

struct State { unsigned sm = 0, mem = 0, mw = 0, temp = 0; };
static nvmlDevice_t nd; static bool nvmlOk = false;
static State state() {
  State s; if (!nvmlOk) return s;
  nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &s.sm); nvmlDeviceGetClockInfo(nd, NVML_CLOCK_MEM, &s.mem);
  nvmlDeviceGetPowerUsage(nd, &s.mw);
  nvmlTemperature_t temperature = {};
  temperature.version = nvmlTemperature_v1;
  temperature.sensorType = NVML_TEMPERATURE_GPU;
  if (nvmlDeviceGetTemperatureV(nd, &temperature) == NVML_SUCCESS && temperature.temperature >= 0)
    s.temp = static_cast<unsigned>(temperature.temperature);
  return s;
}

int main(int argc, char** argv) {
  const bool csv = getenv("CSV"); const int T = 256;
  nvmlOk = nvmlInit() == NVML_SUCCESS && nvmlDeviceGetHandleByIndex(0, &nd) == NVML_SUCCESS;

  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
  int clk = 0, bus = 0, l2 = 0, sms = 0, occ = 0;
  CK(cudaDeviceGetAttribute(&clk, cudaDevAttrMemoryClockRate, 0));  // deprecated, may be 0
  CK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0));
  CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, copy_k<1>, T, 0));
  const double peak = getenv("PEAK") ? atof(getenv("PEAK")) : 2.0 * clk * 1e3 * bus / 8 / 1e9;

  size_t freeB, tot; CK(cudaMemGetInfo(&freeB, &tot));
  size_t lo = 64ull << 10, hi = 1ull << 30;
  while (2 * hi + (256ull << 20) > freeB) hi >>= 1;
  if (argc > 1) {
    char* e; double v = strtod(argv[1], &e);
    size_t m = *e == 'G' ? 1ull << 30 : *e == 'M' ? 1ull << 20 : *e == 'K' ? 1ull << 10 : 1;
    lo = hi = std::min((size_t)(v * m) & ~size_t{15}, hi);
  } 

  FILE* info = csv ? stderr : stdout;
  State s0 = state();
  fprintf(info, "\n%s | sm_%d%d | %d SMs | L2 %d MiB | %d-bit @ %d kHz\n", p.name, p.major, p.minor, sms, l2 >> 20, bus, clk);
  fprintf(info, "predicted peak %.1f GB/s | idle state: sm %u MHz, mem %u MHz, %.1f W, %u C%s\n", peak,
          s0.sm, s0.mem, s0.mw / 1000.0, s0.temp, nvmlOk ? "" : " (NVML n/a)");
  fprintf(info, "10 warmup + 100 timed | GB/s columns: medians, back-to-back | lat_us: single launch\n\n");

  void *in, *out; unsigned long long* bad; unsigned* sink;
  CK(cudaMalloc(&in, hi)); CK(cudaMalloc(&out, hi)); CK(cudaMalloc(&bad, 8)); CK(cudaMalloc(&sink, 4));
  fill<<<sms * 8, T>>>((unsigned*)in, hi / 4); CK(cudaDeviceSynchronize());
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

  auto check = [&](size_t b) {
    unsigned long long n = 0; CK(cudaMemset(bad, 0, 8));
    diff<<<sms * 8, T>>>((const unsigned*)in, (const unsigned*)out, b / 4, bad);
    CK(cudaMemcpy(&n, bad, 8, cudaMemcpyDeviceToHost)); return n == 0;
  };

  if (csv) printf("bytes,lat_us,copy_GBps,copy_x4_GBps,read_GBps,write_GBps,memcpy_GBps,pct_peak,cv_pct,regime,sm_MHz,mem_MHz,W,ok\n");
  else printf("%-9s %7s %7s %7s %7s %7s %7s %6s %5s  %-6s %10s %5s %s\n%s\n", "size", "lat_us", "copy", "copy_x4",
              "read", "write", "memcpy", "%spec", "cv%", "regime", "sm/mem MHz", "W", "ok",
              "-----------------------------------------------------------------------------------------------");

  double best[5] = {0}; unsigned memMin = ~0u, memMax = 0; bool allOk = true;
  for (size_t b = lo; b <= hi; b <<= 1) {
    char sz[16]; snprintf(sz, sizeof sz, b >> 20 ? "%zu MiB" : "%zu KiB", b >> 20 ? b >> 20 : b >> 10);
    nvtxRangePushA(sz);
    const size_t n = b / 16;
    const int grid = (int)std::min<size_t>((n + T - 1) / T, (size_t)sms * occ);
    const int reps = b <= (4ull << 20) ? 20 : 1;
    auto c1 = [&] { copy_k<1><<<grid, T>>>((const uint4*)in, (uint4*)out, n); };
    auto c4 = [&] { copy_k<4><<<grid, T>>>((const uint4*)in, (uint4*)out, n); };

    CK(cudaMemset(out, 0, b)); Stat k1 = bench(c1, reps, e0, e1); bool ok = check(b);
    State st = state(); 
    // sampled right after the main timed loop
    Stat lat = reps > 1 ? bench(c1, 1, e0, e1) : k1;
    CK(cudaMemset(out, 0, b)); Stat k4 = bench(c4, reps, e0, e1); ok = ok && check(b);
    Stat rd = bench([&] { read_k<<<grid, T>>>((const uint4*)in, n, sink); }, reps, e0, e1);
    Stat wr = bench([&] { write_k<<<grid, T>>>((uint4*)out, n); }, reps, e0, e1);
    Stat mc = bench([&] { CK(cudaMemcpyAsync(out, in, b, cudaMemcpyDeviceToDevice)); }, reps, e0, e1);
    CK(cudaGetLastError());
    nvtxRangePop();

    const double g[5] = { gbps(2.0 * b, k1.med), gbps(2.0 * b, k4.med), gbps(b, rd.med), gbps(b, wr.med), gbps(2.0 * b, mc.med) };
    const char* rg = lat.med < 6.5 ? "launch" : 2 * b <= (size_t)l2 ? "L2" : "DRAM";  // Heuristic labels.
    if (rg[0] == 'D') {
      for (int i = 0; i < 5; i++) best[i] = std::max(best[i], g[i]);
      memMin = std::min(memMin, st.mem); memMax = std::max(memMax, st.mem);
    }
    allOk &= ok;

    if (csv) printf("%zu,%.2f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%s,%u,%u,%.1f,%s\n", b, lat.med, g[0], g[1], g[2], g[3], g[4],
                    100 * g[0] / peak, k1.cv, rg, st.sm, st.mem, st.mw / 1000.0, ok ? "ok" : "BAD");
    else printf("%-9s %7.2f %7.1f %7.1f %7.1f %7.1f %7.1f %5.1f%% %5.1f  %-6s %5u/%-4u %5.1f %s\n", sz, lat.med, g[0], g[1], g[2],
                g[3], g[4], 100 * g[0] / peak, k1.cv, rg, st.sm, st.mem, st.mw / 1000.0, ok ? "ok" : "MISMATCH");
    fflush(stdout);
  }

  if (!csv && best[0] > 0) {
    State s1 = state();
    printf("\nDRAM ceilings (best median past L2), GB/s:\n");
    printf("  copy %.1f (%.1f%% of spec) | copy_x4 %.1f | read %.1f | write %.1f | cudaMemcpy %.1f\n",
           best[0], 100 * best[0] / peak, best[1], best[2], best[3], best[4]);
    printf("GEMV-style floor (512 MiB read at read ceiling): %.2f ms\n", 536870912.0 / (best[2] * 1e3) / 1e3);
    if (nvmlOk) {
      printf("mem clock during DRAM rows: %u..%u MHz | end state: sm %u MHz, %.1f W, %u C\n",
             memMin, memMax, s1.sm, s1.mw / 1000.0, s1.temp);
      if (memMax > 0 && memMax - memMin > memMax / 50) printf("WARNING: mem clock moved >2%% during the sweep; numbers not comparable\n");
    }
    printf("record: plugged in? power mode? next to this output.\n");
  }
  if (!allOk) fprintf(stderr, "RESULT INVALID: output mismatch\n");
  if (nvmlOk) nvmlShutdown();
  return allOk ? 0 : 2;
}
