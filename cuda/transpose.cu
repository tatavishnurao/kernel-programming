// FP32 out-of-place row-major transpose.
// Build: nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo cuda/transpose.cu -o
// build/transpose
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

constexpr int TILE = 32;
constexpr int BLOCK_ROWS = 8;

void check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(status));
  }
}
#define CUDA(expr) check((expr), #expr)

__global__ void copy_matrix(const float* __restrict__ in,
                            float* __restrict__ out, int h, int w) {
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += BLOCK_ROWS) {
    if (x < w && y + j < h) {
      out[size_t(y + j) * w + x] = in[size_t(y + j) * w + x];
    }
  }
}

__global__ void transpose_naive(const float* __restrict__ in,
                                float* __restrict__ out, int h, int w) {
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += BLOCK_ROWS) {
    if (x < w && y + j < h) {
      out[size_t(x) * h + y + j] = in[size_t(y + j) * w + x];
    }
  }
}

template <int PAD>
__global__ void transpose_tiled(const float* __restrict__ in,
                                float* __restrict__ out, int h, int w) {
  __shared__ float tile[TILE][TILE + PAD];
  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += BLOCK_ROWS) {
    if (x < w && y + j < h) {
      tile[threadIdx.y + j][threadIdx.x] = in[size_t(y + j) * w + x];
    }
  }
  __syncthreads();

  int ox = blockIdx.y * TILE + threadIdx.x;
  int oy = blockIdx.x * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += BLOCK_ROWS) {
    if (ox < h && oy + j < w) {
      out[size_t(oy + j) * h + ox] = tile[threadIdx.x][threadIdx.y + j];
    }
  }
}

struct Buffer {
  float* p = nullptr;
  explicit Buffer(size_t n) {
    CUDA(cudaMalloc(&p, n * sizeof(float)));
  }
  ~Buffer() {
    if (p) {
      cudaFree(p);
    }
  }
  Buffer(const Buffer&) = delete;
};

struct Event {
  cudaEvent_t event{};
  Event() {
    CUDA(cudaEventCreate(&event));
  }
  ~Event() {
    cudaEventDestroy(event);
  }
};

struct Opt {
  int h = 8192, w = 8192, iters = 100, repeats = 7, warmup = 10;
  std::string kernel = "padded", mode = "bench";
  bool self = false;
};

int positive(const char* text, int limit) {
  std::string s(text);
  size_t n = 0;
  long long x = std::stoll(s, &n);
  if (n != s.size() || x < 1 || x > limit) {
    throw std::runtime_error("invalid positive integer: " + s);
  }
  return int(x);
}

Opt parse(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--self-test") {
      o.self = true;
      continue;
    }
    if (k == "--help") {
      std::puts(
          "transpose [--h H --w W] [--kernel copy|naive|tiled|padded] "
          "[--mode bench|profile] [--iters N --repeats N --warmup N] "
          "[--self-test]");
      std::exit(0);
    }
    if (i + 1 >= argc) {
      throw std::runtime_error("missing value for " + k);
    }
    const char* v = argv[++i];
    if (k == "--h") {
      o.h = positive(v, 65535);
    } else if (k == "--w") {
      o.w = positive(v, 65535);
    } else if (k == "--iters") {
      o.iters = positive(v, 1000000);
    } else if (k == "--repeats") {
      o.repeats = positive(v, 101);
    } else if (k == "--warmup") {
      o.warmup = positive(v, 100000);
    } else if (k == "--kernel") {
      o.kernel = v;
    } else if (k == "--mode") {
      o.mode = v;
    } else {
      throw std::runtime_error("unknown option: " + k);
    }
  }
  if (o.kernel != "copy" && o.kernel != "naive" && o.kernel != "tiled" &&
      o.kernel != "padded") {
    throw std::runtime_error("invalid kernel");
  }
  if (o.mode != "bench" && o.mode != "profile") {
    throw std::runtime_error("invalid mode");
  }
  return o;
}

void run(const Opt& o) {
  size_t n = size_t(o.h) * o.w;
  size_t bytes = n * sizeof(float), free_bytes = 0, total = 0;
  CUDA(cudaMemGetInfo(&free_bytes, &total));
  if (bytes > free_bytes / 3) {
    throw std::runtime_error(
        "two buffers require over two thirds of free VRAM; reduce dimensions");
  }

  std::vector<float> in(n), out(n);
  for (size_t i = 0; i < n; ++i) {
    in[i] = float((i * 73u) % 65521u) - 32760.0f;
  }
  Buffer a(n), b(n);
  CUDA(cudaMemcpy(a.p, in.data(), bytes, cudaMemcpyHostToDevice));
  CUDA(cudaMemset(b.p, 0xff, bytes));

  dim3 block(TILE, BLOCK_ROWS),
      grid((o.w + TILE - 1) / TILE, (o.h + TILE - 1) / TILE);
  auto launch = [&]() {
    if (o.kernel == "copy") {
      copy_matrix<<<grid, block>>>(a.p, b.p, o.h, o.w);
    } else if (o.kernel == "naive") {
      transpose_naive<<<grid, block>>>(a.p, b.p, o.h, o.w);
    } else if (o.kernel == "tiled") {
      transpose_tiled<0><<<grid, block>>>(a.p, b.p, o.h, o.w);
    } else {
      transpose_tiled<1><<<grid, block>>>(a.p, b.p, o.h, o.w);
    }
    CUDA(cudaGetLastError());
  };

  launch();
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(out.data(), b.p, bytes, cudaMemcpyDeviceToHost));
  for (int y = 0; y < o.h; ++y) {
    for (int x = 0; x < o.w; ++x) {
      size_t src = size_t(y) * o.w + x;
      size_t dst = o.kernel == "copy" ? src : size_t(x) * o.h + y;
      if (out[dst] != in[src]) {
        std::fprintf(stderr, "FAIL kernel=%s y=%d x=%d got=%g expected=%g\n",
                     o.kernel.c_str(), y, x, out[dst], in[src]);
        throw std::runtime_error("correctness failed");
      }
    }
  }
  std::printf("PASS kernel=%s H=%d W=%d elements=%zu full_exact_check\n",
              o.kernel.c_str(), o.h, o.w, n);
  if (o.self) {
    return;
  }

  for (int i = 0; i < o.warmup; ++i) {
    launch();
  }
  CUDA(cudaDeviceSynchronize());
  if (o.mode == "profile") {
    std::puts("PROFILE_BEGIN");
    std::fflush(stdout);
    CUDA(cudaProfilerStart());
    launch();
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaProfilerStop());
    std::puts("PROFILE_END");
    return;
  }

  Event begin, end;
  std::vector<double> times;
  for (int r = 0; r < o.repeats; ++r) {
    CUDA(cudaEventRecord(begin.event));
    for (int i = 0; i < o.iters; ++i) {
      launch();
    }
    CUDA(cudaEventRecord(end.event));
    CUDA(cudaEventSynchronize(end.event));
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms, begin.event, end.event));
    times.push_back(double(ms) / o.iters);
    std::printf("batch=%d mean_ms=%.9g\n", r, times.back());
  }

  std::sort(times.begin(), times.end());
  size_t z = times.size();
  double ms = z % 2 ? times[z / 2] : (times[z / 2 - 1] + times[z / 2]) / 2;
  std::printf(
      "RESULT kernel=%s H=%d W=%d median_batch_mean_ms=%.9g min_ms=%.9g "
      "max_ms=%.9g effective_GB_s=%.6g logical_bytes=%zu\n",
      o.kernel.c_str(), o.h, o.w, ms, times.front(), times.back(),
      2.0 * bytes / (ms * 1e6), 2 * bytes);
  std::puts(
      "Timing: CUDA events, repeated buffers, excludes copies/checks; "
      "effective bandwidth "
      "uses logical read+write bytes, not measured DRAM traffic.");
}

int main(int argc, char** argv) {
  try {
    Opt o = parse(argc, argv);
    cudaDeviceProp p{};
    CUDA(cudaSetDevice(0));
    CUDA(cudaGetDeviceProperties(&p, 0));
    int runtime = 0, driver = 0;
    CUDA(cudaRuntimeGetVersion(&runtime));
    CUDA(cudaDriverGetVersion(&driver));
    std::printf(
        "GPU=%s sm=%d%d SMs=%d L2_bytes=%d runtime=%d driver=%d tile=%d "
        "block_rows=%d\n",
        p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize, runtime,
        driver, TILE, BLOCK_ROWS);
    if (o.self) {
      for (auto shape : std::vector<std::pair<int, int>>{{1, 1},
                                                         {1, 37},
                                                         {37, 1},
                                                         {31, 33},
                                                         {33, 31},
                                                         {65, 97},
                                                         {257, 129}}) {
        for (const char* k : {"copy", "naive", "tiled", "padded"}) {
          o.h = shape.first;
          o.w = shape.second;
          o.kernel = k;
          run(o);
        }
      }
      std::puts("GPU_SELF_TEST_PASS");
    } else {
      run(o);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
