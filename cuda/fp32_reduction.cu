#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA(call) do { cudaError_t e_=(call); if(e_!=cudaSuccess) throw std::runtime_error(std::string(#call)+": "+cudaGetErrorString(e_)); } while(0)
constexpr int BLOCK = 256;
constexpr unsigned MASK = 0xffffffffu;

// Coalesced grid-stride reads
template <bool Shuffle>
__global__ void reduce_stage(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    float sum = 0.0f;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += size_t(blockDim.x) * gridDim.x) sum += in[i];
    __shared__ float shared[BLOCK];
    if constexpr (Shuffle) {
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(MASK, sum, offset);
        if ((threadIdx.x & 31) == 0) shared[threadIdx.x / 32] = sum;
        __syncthreads();
        if (threadIdx.x < 32) {
            sum = threadIdx.x < BLOCK / 32 ? shared[threadIdx.x] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(MASK, sum, offset);
            if (threadIdx.x == 0) out[blockIdx.x] = sum;
        }
    } else {
        shared[threadIdx.x] = sum;
        __syncthreads();
        for (int stride = BLOCK / 2; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) out[blockIdx.x] = shared[0];
    }
}

struct Buffer { float* p=nullptr; explicit Buffer(size_t n) { CUDA(cudaMalloc(&p,n*sizeof(float))); } ~Buffer(){ if(p) cudaFree(p); } Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete; };
struct Event { cudaEvent_t e{}; Event(){CUDA(cudaEventCreate(&e));} ~Event(){if(e) cudaEventDestroy(e);} };

void launch(bool shuffle, const float* in, float* out, size_t n, int blocks) {
    if(shuffle) reduce_stage<true><<<blocks,BLOCK>>>(in,out,n);
    else reduce_stage<false><<<blocks,BLOCK>>>(in,out,n);
    CUDA(cudaGetLastError());
}
void reduce(bool shuffle, const float* in, float* partial, float* out, size_t n, int blocks) {
    launch(shuffle,in,partial,n,blocks);
    launch(shuffle,partial,out,size_t(blocks),1);
}
int main(int argc,char** argv) {
 try {
    size_t n=1u<<24; int iters=100, repeats=7, warmup=10; std::string mode="shuffle", pattern="mixed"; bool profile=false, selftest=false;
    auto value=[&](int& i)->const char* { if(i+1>=argc) throw std::runtime_error(std::string("missing value for ")+argv[i]); return argv[++i]; };
    auto positive=[&](const char* s)->unsigned long long { if(!*s || *s=='-' || *s=='+') throw std::runtime_error("expected a non-negative integer"); char* end=nullptr; errno=0; auto v=std::strtoull(s,&end,10); if(errno || *end) throw std::runtime_error("invalid integer"); return v; };
    for(int i=1;i<argc;++i) {
        if(!std::strcmp(argv[i],"--n")) {auto v=positive(value(i)); if(v>SIZE_MAX/sizeof(float)) throw std::runtime_error("n too large"); n=size_t(v);}
        else if(!std::strcmp(argv[i],"--iters")) {auto v=positive(value(i)); if(v<1 || v>1000000) throw std::runtime_error("iters out of range"); iters=int(v);}
        else if(!std::strcmp(argv[i],"--repeats")) {auto v=positive(value(i)); if(v<1 || v>1000) throw std::runtime_error("repeats out of range"); repeats=int(v);}
        else if(!std::strcmp(argv[i],"--warmup")) {auto v=positive(value(i)); if(v>100000) throw std::runtime_error("warmup out of range"); warmup=int(v);}
        else if(!std::strcmp(argv[i],"--kernel")) mode=value(i);
        else if(!std::strcmp(argv[i],"--pattern")) pattern=value(i);
        else if(!std::strcmp(argv[i],"--profile")) profile=true;
        else if(!std::strcmp(argv[i],"--self-test")) selftest=true;
        else if(!std::strcmp(argv[i],"--help")) {std::puts("--n N --kernel shared|shuffle --pattern mixed|ones --warmup N --iters N --repeats N --profile --self-test"); return 0;}
        else throw std::runtime_error(std::string("unknown argument: ")+argv[i]);
    }
    if(mode!="shared" && mode!="shuffle") throw std::runtime_error("kernel must be shared or shuffle");
    if(pattern!="mixed" && pattern!="ones") throw std::runtime_error("pattern must be mixed or ones");
    int device=0; CUDA(cudaGetDevice(&device)); cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,device));
    std::printf("GPU=%s SM=%d compute=%d.%d block=%d\n",prop.name,prop.multiProcessorCount,prop.major,prop.minor,BLOCK);
    auto run=[&](size_t count,bool shuffle,const std::string& pat,bool bench) {
        // Tunable CTA cap.
        size_t chunks=count/BLOCK+(count%BLOCK!=0); int blocks=int(std::max<size_t>(1,std::min<size_t>(chunks,size_t(prop.multiProcessorCount)*32)));
        std::vector<float> h(count); double reference=0, abs_sum=0;
        for(size_t i=0;i<count;++i) {h[i]=pat=="ones"?1.0f:float(int(i%251)-125)/128.0f; reference+=double(h[i]); abs_sum+=std::abs(double(h[i]));}
        Buffer input(std::max<size_t>(count,1)); Buffer partial{size_t(blocks)}; Buffer output(1);
        if(count) CUDA(cudaMemcpy(input.p,h.data(),count*sizeof(float),cudaMemcpyHostToDevice));
        reduce(shuffle,input.p,partial.p,output.p,count,blocks);
        float got=0; CUDA(cudaMemcpy(&got,output.p,sizeof got,cudaMemcpyDeviceToHost));
        // Scale-aware tolerance for cancellation.
        const double error=std::abs(double(got)-reference), tol=1e-5+1e-5*abs_sum;
        if(!std::isfinite(got) || error>tol) throw std::runtime_error("correctness check failed: abs error="+std::to_string(error)+" tolerance="+std::to_string(tol));
        if(!bench) return;
        std::printf("kernel=%s n=%zu blocks=%d pattern=%s reference=%.9g gpu=%.9g abs_error=%.6g tolerance=%.6g\n",shuffle?"shuffle":"shared",count,blocks,pat.c_str(),reference,double(got),error,tol);
        for(int i=0;i<warmup;++i) reduce(shuffle,input.p,partial.p,output.p,count,blocks);
        CUDA(cudaDeviceSynchronize());
        if(profile) {
            CUDA(cudaProfilerStart()); reduce(shuffle,input.p,partial.p,output.p,count,blocks); CUDA(cudaDeviceSynchronize()); CUDA(cudaProfilerStop());
            std::puts("profile range: one complete two-stage reduction"); return;
        }
        Event start, stop; std::vector<float> samples; samples.reserve(size_t(repeats));
        for(int r=0;r<repeats;++r) { CUDA(cudaEventRecord(start.e)); for(int i=0;i<iters;++i) reduce(shuffle,input.p,partial.p,output.p,count,blocks); CUDA(cudaEventRecord(stop.e)); CUDA(cudaEventSynchronize(stop.e)); float ms=0; CUDA(cudaEventElapsedTime(&ms,start.e,stop.e)); samples.push_back(ms/iters); }
        std::sort(samples.begin(),samples.end()); double median=samples[samples.size()/2]; if(samples.size()%2==0) median=(samples[samples.size()/2-1]+median)/2;
        std::printf("median_batch_mean_ms=%.6f min=%.6f max=%.6f input_only_GB_s=%.3f repeats=%d iterations_per_batch=%d\n",median,double(samples.front()),double(samples.back()),median>0?double(count)*sizeof(float)/1e6/median:0.0,repeats,iters);
    };
    if(selftest) {for(size_t count: {size_t(0),size_t(1),size_t(31),size_t(32),size_t(33),size_t(255),size_t(256),size_t(257),size_t(100003)}) for(bool sh:{false,true}) for(const char* pat:{"ones","mixed"}) run(count,sh,pat,false); std::puts("PASS: 36 correctness cases"); return 0;}
    run(n,mode=="shuffle",pattern,true); return 0;
 } catch(const std::exception& e) {std::fprintf(stderr,"error: %s\n",e.what());return 1;}
}
