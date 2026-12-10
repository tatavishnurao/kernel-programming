// FP32 y = W x, W row-major [N,K], batch M=1.
// Build: nvcc -O3 -lineinfo -arch=sm_89 -o build/gemv cuda/gemv.cu -lcublas
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <stdexcept>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s\n", cudaGetErrorString(e)); exit(1); } } while (0)
#define BL(x) do { if ((x) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS failure\n"); exit(1); } } while (0)

// Each warp reduces one row; neighboring lanes read neighboring weights.
__global__ void gemv_kernel(const float* __restrict__ w, const float* __restrict__ x,
                            float* __restrict__ y, int n, int k) {
  int lane = threadIdx.x % 32;
  int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= n) return;
  float sum = 0;
  for (int col = lane; col < k; col += 32)
    sum = fmaf(w[(size_t)row * k + col], x[col], sum);
  for (int offset = 16; offset; offset /= 2)
    sum += __shfl_down_sync(0xffffffffu, sum, offset);
  if (lane == 0) y[row] = sum;
}

struct Stat { double median, p95, cv; };
static Stat summarize(std::vector<float> times) {
  double mean = 0, variance = 0;
  for (float t : times) mean += t / times.size();
  for (float t : times) variance += (t - mean) * (t - mean) / times.size();
  std::sort(times.begin(), times.end());
  return {times[times.size()/2], times[(times.size()*95-1)/100], 100 * sqrt(variance) / mean};
}
template<class F, class G> void bench(F f, G g, int reps, Stat& custom, Stat& vendor) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  for (int i = 0; i < 20; ++i) { f(); g(); }
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  auto measure = [&](auto launch) {
    float t;
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) launch();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t, a, b));
    return t * 1000 / reps;
  };
  std::vector<float> ct(30), vt(30);
  for (int i = 0; i < 30; ++i) {
    if (i % 2 == 0) { ct[i] = measure(f); vt[i] = measure(g); }
    else { vt[i] = measure(g); ct[i] = measure(f); }
  }
  CK(cudaGetLastError());
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  custom = summarize(ct); vendor = summarize(vt);
}

static int positive(const char* text) {
  std::string s(text); size_t used = 0;
  long value = std::stol(s, &used);
  if (used != s.size() || value < 1 || value > 65536)
    throw std::runtime_error("Dimensions must be integers in [1,65536]");
  return int(value);
}

int main(int argc, char** argv) {
  if (argc != 1 && argc != 3) { fprintf(stderr, "Usage: %s [N K]\n", argv[0]); return 1; }
  int input_n = 0, input_k = 0;
  try { if (argc == 3) { input_n = positive(argv[1]); input_k = positive(argv[2]); } }
  catch (const std::exception& e) { fprintf(stderr, "%s\n", e.what()); return 1; }
  double ceiling = getenv("PEAK") ? atof(getenv("PEAK")) : 231.7;
  if (!(ceiling > 0)) return 1;
  cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
  printf("%s | FP32 | M=1 | weight bandwidth reference %.1f GB/s\n", prop.name, ceiling);
  printf("Timing: 20 warmups each, 30 alternating batches of 20 launches; batch-mean distributions.\n");
  cublasHandle_t handle; BL(cublasCreate(&handle));
  BL(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
  bool all_ok = true;
  for (int shape : {1024, 2048, 4096, 8192}) {
    int n = argc == 3 ? input_n : shape;
    int k = argc == 3 ? input_k : shape;
    if (n <= 0 || k <= 0) { fprintf(stderr, "N and K must be positive\n"); return 1; }
    size_t count = (size_t)n * k;
    std::vector<float> hw(count), hx(k), actual(n), vendor(n);
    std::vector<double> expected(n);
    unsigned rng = 12345;
    auto random_value = [&] {
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
      return float(rng >> 8) / 8388608.0f - 1.0f;
    };
    for (float& value : hw) value = random_value();
    for (float& value : hx) value = random_value();
    for (int r = 0; r < n; ++r) {
      double sum = 0;
      for (int c = 0; c < k; ++c) sum += double(hw[(size_t)r * k + c]) * hx[c];
      expected[r] = sum;
    }
    float *w, *x, *y, *ref;
    CK(cudaMalloc(&w, count * sizeof(float))); CK(cudaMalloc(&x, k * sizeof(float)));
    CK(cudaMalloc(&y, n * sizeof(float))); CK(cudaMalloc(&ref, n * sizeof(float)));
    CK(cudaMemcpy(w, hw.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x, hx.data(), k * sizeof(float), cudaMemcpyHostToDevice));
    auto launch = [&] { gemv_kernel<<<(n + 7) / 8, 256>>>(w, x, y, n, k); };
    float alpha = 1, beta = 0;
    auto baseline = [&] { BL(cublasSgemv(handle, CUBLAS_OP_T, k, n, &alpha, w, k, x, 1, &beta, ref, 1)); };
    Stat s, b; bench(launch, baseline, 20, s, b);
    CK(cudaGetLastError());
    CK(cudaMemcpy(actual.data(), y, n * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vendor.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    bool ok = true, vendor_ok = true; double error = 0, vendor_error = 0;
    for (int i = 0; i < n; ++i) {
      double e = fabs(double(actual[i]) - expected[i]); error = std::max(error, e);
      double tol = 1e-3 + 1e-4 * fabs(expected[i]);
      double ve = fabs(double(vendor[i]) - expected[i]); vendor_error = std::max(vendor_error, ve);
      ok &= std::isfinite(actual[i]) && e <= tol;
      vendor_ok &= std::isfinite(vendor[i]) && ve <= tol;
    }
    double bytes = count * sizeof(float), bw = bytes / (s.median * 1000);
    int active_blocks = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, gemv_kernel, 256, 0));
    double floor = bytes / (ceiling * 1000);
    printf("\nSHAPE       M=1 N=%d K=%d | FP32 | W row-major\n", n, k);
    printf("PREDICTION  weights %.2f MiB | useful bytes %.0f | AI %.3f FLOP/B\n",
           bytes / (1024 * 1024), bytes + 4.0 * (n + k), 2.0 * n * k / (bytes + 4.0 * (n + k)));
    printf("CEILING     %.1f GB/s | weight-only floor %.2f us | weights %s L2\n",
           ceiling, floor, bytes > prop.l2CacheSize ? "exceed" : "fit in");
    printf("TRUST       CPU FP64 reference | custom %s max abs %.6g | cuBLAS %s max abs %.6g\n", ok ? "PASS" : "FAIL", error, vendor_ok ? "PASS" : "FAIL", vendor_error);
    printf("TOLERANCE   abs(error) <= 1e-3 + 1e-4 * abs(reference)\n");
    printf("TIMING      median %.2f us | p95 %.2f us | p95/median %.2fx | CV %.1f%%\n",
           s.median, s.p95, s.p95 / s.median, s.cv);
    printf("THROUGHPUT  weight-effective %.1f GB/s | %.1f%% of historical reference | floor gap %.2f us\n", bw, 100 * bw / ceiling, s.median - floor);
    printf("BASELINE    cuBLAS %.2f us | custom speedup %.2fx | cuBLAS CV %.1f%%\n", b.median, b.median / s.median, b.cv);
    const int blocks = (n + 7) / 8;
    const double waves = static_cast<double>(blocks) / (prop.multiProcessorCount * active_blocks);
    printf("LAUNCH      %d blocks x 256 threads | %d resident blocks/SM | %.2f waves\n",
           blocks, active_blocks, waves);
    if (bytes <= prop.l2CacheSize) printf("CAUTION     Repeated weights may be cached; DRAM reference %% is not DRAM utilization.\n");
    if (bw > ceiling && bytes > prop.l2CacheSize) printf("CAUTION     Exceeds historical BW reference; remeasure a read ceiling under matching machine conditions.\n");
    if (s.cv > 5 || b.cv > 5) printf("CAUTION     Timing CV exceeds 5%%; repeat under stable clocks and power.\n");
    all_ok &= ok && vendor_ok;
    CK(cudaFree(w)); CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(ref));
    if (argc == 3) break;
  }
  BL(cublasDestroy(handle));
  return all_ok ? 0 : 2;
}
