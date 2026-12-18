"""NVK (sm75) MSST 推理加速算子。

只用于 CUDA 推理/AMP 路径，训练与不支持的环境自动回退到原始 PyTorch 实现。
可通过环境变量 NVK_MSST_FAST=0 关闭全部快速路径。
"""

import ctypes
import os

import torch

_DISABLED = os.environ.get("NVK_MSST_FAST", "1") == "0"
_DEBUG = os.environ.get("NVK_MSST_FAST_DEBUG", "0") == "1"
_INIT_TRIED = False
_OK = False
_MOD = None
_FUNCS = {}

_nvrtc = None
_cuda = None


def _load_lib(names):
    last_err = None
    for name in names:
        try:
            return ctypes.CDLL(name)
        except Exception as ex:  # pragma: no cover
            last_err = ex
    root = os.environ.get("NVK_CUDA_USERLAND", "/Library/SkyOneCode/cuda-sm75")
    for filename in names:
        p = os.path.join(root, "lib", filename)
        if os.path.exists(p):
            try:
                return ctypes.CDLL(p)
            except Exception as ex:  # pragma: no cover
                last_err = ex
    if last_err is not None:
        raise last_err
    raise OSError("cuda libraries not found")


def _setup_api():
    global _nvrtc, _cuda
    _nvrtc = _load_lib(["libnvrtc.dylib", "libnvrtc.so.12"])
    _cuda = _load_lib(["libcuda.dylib", "libcuda.so.1"])

    _nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _nvrtc.nvrtcCompileProgram.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p),
    ]
    _nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    _nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _nvrtc.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    _nvrtc.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    _nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    _cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    _cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    _cuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    _cuda.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]


def _cu_check(res, what):
    if res != 0:
        s = ctypes.c_char_p()
        try:
            _cuda.cuGetErrorString(res, ctypes.byref(s))
        except Exception:
            pass
        msg = s.value.decode(errors="replace") if s.value else ""
        raise RuntimeError(f"{what} CUDA error {res}: {msg}")


_CUDA_SRC = r'''
__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ unsigned short f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
__device__ __forceinline__ unsigned int pack2h(float a, float b) {
    return (unsigned int)f2h(a) | ((unsigned int)f2h(b) << 16);
}
__device__ __forceinline__ float2 unpack2h(unsigned int v) {
    float2 r;
    r.x = h2f((unsigned short)(v & 0xffffu));
    r.y = h2f((unsigned short)((v >> 16) & 0xffffu));
    return r;
}

// qkv contiguous (B*N, 3*H*D) fp16; D=64 fixed, D2=32.
// In-place rotate q and k, leave v untouched.
extern "C" __global__ void rotary_qkv_f16(
    unsigned int* qkv,
    const unsigned short* cos_tab,
    const unsigned short* sin_tab,
    int B, int N, int H, int rows_per_block)
{
    const int D2 = 32;
    const int tid = threadIdx.x;
    const int h = tid / D2;
    const int p = tid % D2;
    const int n = blockIdx.x;
    if (n >= N || h >= H) return;
    const int row_u32 = 3 * H * D2;
    const int q_off = h * D2 + p;
    const int k_off = H * D2 + h * D2 + p;
    const float c = h2f(cos_tab[n * D2 + p]);
    const float s = h2f(sin_tab[n * D2 + p]);
    const int b0 = blockIdx.y * rows_per_block;
    for (int i = 0; i < rows_per_block; ++i) {
        const int b = b0 + i;
        if (b >= B) break;
        unsigned int* row = qkv + (long long)(b * N + n) * row_u32;
        float2 q = unpack2h(row[q_off]);
        float2 k = unpack2h(row[k_off]);
        float q0 = q.x * c - q.y * s;
        float q1 = q.y * c + q.x * s;
        float k0 = k.x * c - k.y * s;
        float k1 = k.y * c + k.x * s;
        row[q_off] = pack2h(q0, q1);
        row[k_off] = pack2h(k0, k1);
    }
}

// x/y contiguous (rows, 384) fp16; gamma is fp32 (384,).
extern "C" __global__ void rmsnorm_384_f16(
    const unsigned int* x,
    unsigned int* y,
    const float* gamma,
    int rows, int rows_per_block, float eps)
{
    __shared__ float warp_sums[4];
    const int D = 384;
    const int tid = threadIdx.x; // 0..95
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = blockIdx.x * rows_per_block;
    const float4 g = reinterpret_cast<const float4*>(gamma)[tid];
    for (int i = 0; i < rows_per_block; ++i) {
        const int r = r0 + i;
        if (r >= rows) break;
        const uint2 xv = reinterpret_cast<const uint2*>(x + (long long)r * (D/2))[tid];
        float2 a = unpack2h(xv.x);
        float2 b = unpack2h(xv.y);
        float ss = a.x*a.x + a.y*a.y + b.x*b.x + b.y*b.y;
        for (int off = 16; off > 0; off >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, off);
        if (lane == 0) warp_sums[warp] = ss;
        __syncthreads();
        float total = warp_sums[0] + warp_sums[1] + warp_sums[2];
        float inv = rsqrtf(total / (float)D + eps);
        uint2 out;
        out.x = pack2h(a.x * inv * g.x, a.y * inv * g.y);
        out.y = pack2h(b.x * inv * g.z, b.y * inv * g.w);
        reinterpret_cast<uint2*>(y + (long long)r * (D/2))[tid] = out;
        __syncthreads();
    }
}

__device__ __forceinline__ void mma1688(float* d, unsigned int a0, unsigned int a1, unsigned int b, const float* c){
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};\n"
    : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
    : "r"(a0),"r"(a1),"r"(b),"f"(c[0]),"f"(c[1]),"f"(c[2]),"f"(c[3]));
}
extern "C" __global__ void mma_test_kernel(const unsigned short* A, const unsigned short* B, float* C){
  int lane=threadIdx.x&31; int g=lane>>2; int t=lane&3;
  unsigned int a[2]; float d[4]={0,0,0,0};
  a[0] = (unsigned int)A[(g)*8 + t*2] | ((unsigned int)A[(g)*8 + t*2+1]<<16);
  a[1] = (unsigned int)A[(g+8)*8 + t*2] | ((unsigned int)A[(g+8)*8 + t*2+1]<<16);
  unsigned int bb = (unsigned int)B[(t*2)*8 + g] | ((unsigned int)B[(t*2+1)*8 + g]<<16);
  mma1688(d, a[0],a[1],bb,d);
  int r0=g, r1=g+8, c0=t*2, c1=t*2+1;
  C[r0*8+c0]=d[0]; C[r0*8+c1]=d[1]; C[r1*8+c0]=d[2]; C[r1*8+c1]=d[3];
}
// q: (B,H,Nq,64) strides given in elements; k/v: (B,H,Nk,64); out contiguous (B,H,Nq,64)
extern "C" __global__ void fmha_f16_d64(
    const unsigned short* q, const unsigned short* k, const unsigned short* v,
    unsigned short* out,
    int B, int H, int Nq, int Nk, float scale,
    int sqb, int sqh, int sqn, int sqd,
    int skb, int skh, int skn, int skd,
    int svb, int svh, int svn, int svd,
    int sob, int soh, int son, int sod)
{
  __shared__ unsigned short Ks[64][72];
  __shared__ unsigned short Vt[64][72];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int bh = blockIdx.y;
  const int b = bh / H;
  const int h = bh % H;
  const int qbase = blockIdx.x * 64;
  const int r0 = qbase + warp*16 + g;
  const int r1 = r0 + 8;
  const long long qoff_h = (long long)b*sqb + (long long)h*sqh;
  const long long koff_h = (long long)b*skb + (long long)h*skh;
  const long long voff_h = (long long)b*svb + (long long)h*svh;
  const long long ooff_h = (long long)b*sob + (long long)h*soh;
  unsigned int qa0[8], qa1[8];
  #pragma unroll
  for (int ks=0; ks<8; ++ks){
    int d = ks*8 + t*2;
    if (r0 < Nq){
      const unsigned short* p = q + qoff_h + (long long)r0*sqn + (long long)d*sqd;
      qa0[ks] = (unsigned int)p[0] | ((unsigned int)p[sqd]<<16);
    } else qa0[ks]=0;
    if (r1 < Nq){
      const unsigned short* p = q + qoff_h + (long long)r1*sqn + (long long)d*sqd;
      qa1[ks] = (unsigned int)p[0] | ((unsigned int)p[sqd]<<16);
    } else qa1[ks]=0;
  }
  float O[8][4];
  #pragma unroll
  for (int i=0;i<8;++i) for(int j=0;j<4;++j) O[i][j]=0.f;
  float m0=-1e30f, m1=-1e30f, l0=0.f, l1=0.f;
  for (int kbase=0; kbase<Nk; kbase+=64){
    // cooperative load K and V tiles
    for (int idx=tid; idx<4096; idx+=128){
      int kk = idx >> 6;
      int dd = idx & 63;
      int gk = kbase + kk;
      unsigned short kv=0, vv=0;
      if (gk < Nk){
        kv = k[koff_h + (long long)gk*skn + (long long)dd*skd];
        vv = v[voff_h + (long long)gk*svn + (long long)dd*svd];
      }
      Ks[kk][dd] = kv;
      Vt[dd][kk] = vv;
    }
    __syncthreads();
    float S[8][4];
    #pragma unroll
    for (int i=0;i<8;++i) for(int j=0;j<4;++j) S[i][j]=0.f;
    #pragma unroll
    for (int nt=0; nt<8; ++nt){
      int key_l = nt*8 + g;
      #pragma unroll
      for (int ks=0; ks<8; ++ks){
        unsigned int bb = *reinterpret_cast<const unsigned int*>(&Ks[key_l][ks*8 + t*2]);
        mma1688(S[nt], qa0[ks], qa1[ks], bb, S[nt]);
      }
    }
    // mask invalid keys & scale, compute row max
    float mx0=-1e30f, mx1=-1e30f;
    #pragma unroll
    for (int nt=0; nt<8; ++nt){
      int c0 = nt*8 + t*2; int c1=c0+1;
      int gk0 = kbase + c0, gk1 = kbase + c1;
      if (gk0 >= Nk){ S[nt][0]=-1e30f; S[nt][2]=-1e30f; }
      if (gk1 >= Nk){ S[nt][1]=-1e30f; S[nt][3]=-1e30f; }
      S[nt][0]*=scale; S[nt][1]*=scale; S[nt][2]*=scale; S[nt][3]*=scale;
      mx0 = fmaxf(mx0, fmaxf(S[nt][0], S[nt][1]));
      mx1 = fmaxf(mx1, fmaxf(S[nt][2], S[nt][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    float al0 = expf(m0 - mn0), al1 = expf(m1 - mn1);
    l0 *= al0; l1 *= al1;
    #pragma unroll
    for (int i=0;i<8;++i){ O[i][0]*=al0; O[i][1]*=al0; O[i][2]*=al1; O[i][3]*=al1; }
    float s0=0.f, s1=0.f;
    unsigned int pa0[8], pa1[8];
    #pragma unroll
    for (int nt=0; nt<8; ++nt){
      float p00 = expf(S[nt][0]-mn0), p01=expf(S[nt][1]-mn0);
      float p10 = expf(S[nt][2]-mn1), p11=expf(S[nt][3]-mn1);
      s0 += p00+p01; s1 += p10+p11;
      pa0[nt] = pack2h(p00,p01);
      pa1[nt] = pack2h(p10,p11);
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    l0 += s0; l1 += s1; m0 = mn0; m1 = mn1;
    #pragma unroll
    for (int nt=0; nt<8; ++nt){
      int dim_l = nt*8 + g;
      #pragma unroll
      for (int ks=0; ks<8; ++ks){
        unsigned int bb = *reinterpret_cast<const unsigned int*>(&Vt[dim_l][ks*8 + t*2]);
        mma1688(O[nt], pa0[ks], pa1[ks], bb, O[nt]);
      }
    }
    __syncthreads();
  }
  float inv0 = 1.f/l0, inv1=1.f/l1;
  #pragma unroll
  for (int nt=0; nt<8; ++nt){
    int c0 = nt*8 + t*2;
    if (r0 < Nq){
      out[ooff_h + (long long)r0*son + (long long)c0] = f2h(O[nt][0]*inv0);
      out[ooff_h + (long long)r0*son + (long long)(c0+1)] = f2h(O[nt][1]*inv0);
    }
    if (r1 < Nq){
      out[ooff_h + (long long)r1*son + (long long)c0] = f2h(O[nt][2]*inv1);
      out[ooff_h + (long long)r1*son + (long long)(c0+1)] = f2h(O[nt][3]*inv1);
    }
  }
}

// Fused attention gate + head merge: y[b,n,h*D+d] = out[b,h,n,d] * sigmoid(gates[b,n,h]).
// D=64 fixed; out last-dim stride must be 1 and the h/n/b starts 4-half aligned.
extern "C" __global__ void gate_out_f16(
    const unsigned short* out,
    const unsigned short* gates,
    unsigned short* y,
    int B, int N, int H,
    int ob, int oh, int on,
    int gb, int gn, int gh)
{
  const int row = blockIdx.x; /* b*N + n */
  const int b = row / N;
  const int n = row - b * N;
  const int total = H * 64;
  const int tid = threadIdx.x;
  for (int j = tid * 4; j < total; j += blockDim.x * 4) {
    const int h = j >> 6;
    const int d = j & 63;
    const float g = h2f(gates[(long long)b * gb + (long long)n * gn + (long long)h * gh]);
    const float s = 1.0f / (1.0f + __expf(-g));
    const unsigned short* p = out + (long long)b * ob + (long long)h * oh + (long long)n * on + d;
    const unsigned int w0 = reinterpret_cast<const unsigned int*>(p)[0];
    const unsigned int w1 = reinterpret_cast<const unsigned int*>(p)[1];
    const float2 a = unpack2h(w0);
    const float2 c = unpack2h(w1);
    unsigned int* q = reinterpret_cast<unsigned int*>(
        y + (long long)row * total + j);
    q[0] = pack2h(a.x * s, a.y * s);
    q[1] = pack2h(c.x * s, c.y * s);
  }
}

// ---- second-generation fmha: vectorized uint4 staging + ldmatrix.x4 ----
__device__ __forceinline__ unsigned fmha_smem_u32(const void* p) {
  unsigned long long a;
  asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
  return (unsigned)(a & 0xffffffffu);
}
__device__ __forceinline__ void fmha_ldm_x4(unsigned addr,
    unsigned* r0, unsigned* r1, unsigned* r2, unsigned* r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(*r0), "=r"(*r1), "=r"(*r2), "=r"(*r3) : "r"(addr));
}
__device__ __forceinline__ void fmha_ldm_x4_trans(unsigned addr,
    unsigned* r0, unsigned* r1, unsigned* r2, unsigned* r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(*r0), "=r"(*r1), "=r"(*r2), "=r"(*r3) : "r"(addr));
}

template<int BR, int THREADS>
__device__ __forceinline__ void fmha_body_fast(
    const unsigned short* q, const unsigned short* k, const unsigned short* v,
    unsigned short* out,
    int B, int H, int Nq, int Nk, float scale,
    int sqb, int sqh, int sqn,
    int skb, int skh, int skn,
    int svb, int svh, int svn,
    int sob, int soh, int son)
{
  __shared__ __align__(16) unsigned short Ks[64][72];
  __shared__ __align__(16) unsigned short Vs[64][72];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int bh = blockIdx.y;
  const int b = bh / H;
  const int h = bh - b * H;
  const int qbase = blockIdx.x * BR;
  const int r0 = qbase + warp * 16 + g;
  const int r1 = r0 + 8;
  const long long qoff_h = (long long)b * sqb + (long long)h * sqh;
  const long long koff_h = (long long)b * skb + (long long)h * skh;
  const long long voff_h = (long long)b * svb + (long long)h * svh;
  const long long ooff_h = (long long)b * sob + (long long)h * soh;

  unsigned int qa0[8], qa1[8];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int d = ks * 8 + t * 2;
    if (r0 < Nq)
      qa0[ks] = *reinterpret_cast<const unsigned int*>(
          q + qoff_h + (long long)r0 * sqn + d);
    else
      qa0[ks] = 0u;
    if (r1 < Nq)
      qa1[ks] = *reinterpret_cast<const unsigned int*>(
          q + qoff_h + (long long)r1 * sqn + d);
    else
      qa1[ks] = 0u;
  }

  float O[8][4];
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 4; ++j) O[i][j] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

  const unsigned ks_base = fmha_smem_u32(&Ks[0][0]);
  const unsigned vs_base = fmha_smem_u32(&Vs[0][0]);

  for (int kbase = 0; kbase < Nk; kbase += 64) {
    // vectorized staging: 64 keys x 64 dims = 512 chunks of 8 halfs (16B)
    const int lanegrp = lane >> 3;
    const int lanerow = lane & 7;
    #pragma unroll
    for (int i = 0; i < 512 / THREADS; ++i) {
      const int c = tid + i * THREADS;
      const int row = c >> 3;
      const int col8 = (c & 7) * 8;
      const int gk = kbase + row;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv = kv;
      if (gk < Nk) {
        kv = *reinterpret_cast<const uint4*>(
            k + koff_h + (long long)gk * skn + col8);
        vv = *reinterpret_cast<const uint4*>(
            v + voff_h + (long long)gk * svn + col8);
      }
      *reinterpret_cast<uint4*>(&Ks[row][col8]) = kv;
      *reinterpret_cast<uint4*>(&Vs[row][col8]) = vv;
    }
    __syncthreads();

    // ---- QK^T: S[nt] -= qa x K-tile ----
    float S[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 4; ++j) S[i][j] = 0.f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      const unsigned row_off = (unsigned)((lanegrp * 8 + lanerow) * 72 + ks * 8) * 2u;
      const unsigned row_off2 = (unsigned)(((lanegrp + 4) * 8 + lanerow) * 72 + ks * 8) * 2u;
      fmha_ldm_x4(ks_base + row_off, &b0, &b1, &b2, &b3);
      fmha_ldm_x4(ks_base + row_off2, &b4, &b5, &b6, &b7);
      mma1688(S[0], qa0[ks], qa1[ks], b0, S[0]);
      mma1688(S[1], qa0[ks], qa1[ks], b1, S[1]);
      mma1688(S[2], qa0[ks], qa1[ks], b2, S[2]);
      mma1688(S[3], qa0[ks], qa1[ks], b3, S[3]);
      mma1688(S[4], qa0[ks], qa1[ks], b4, S[4]);
      mma1688(S[5], qa0[ks], qa1[ks], b5, S[5]);
      mma1688(S[6], qa0[ks], qa1[ks], b6, S[6]);
      mma1688(S[7], qa0[ks], qa1[ks], b7, S[7]);
    }

    // ---- online softmax ----
    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = nt * 8 + t * 2;
      const int gk0 = kbase + c0;
      if (gk0 >= Nk) { S[nt][0] = -1e30f; S[nt][2] = -1e30f; }
      if (gk0 + 1 >= Nk) { S[nt][1] = -1e30f; S[nt][3] = -1e30f; }
      S[nt][0] *= scale; S[nt][1] *= scale;
      S[nt][2] *= scale; S[nt][3] *= scale;
      mx0 = fmaxf(mx0, fmaxf(S[nt][0], S[nt][1]));
      mx1 = fmaxf(mx1, fmaxf(S[nt][2], S[nt][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float al0 = expf(m0 - mn0), al1 = expf(m1 - mn1);
    l0 *= al0; l1 *= al1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      O[i][0] *= al0; O[i][1] *= al0;
      O[i][2] *= al1; O[i][3] *= al1;
    }
    float s0 = 0.f, s1 = 0.f;
    unsigned int pa0[8], pa1[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float p00 = expf(S[nt][0] - mn0), p01 = expf(S[nt][1] - mn0);
      const float p10 = expf(S[nt][2] - mn1), p11 = expf(S[nt][3] - mn1);
      s0 += p00 + p01; s1 += p10 + p11;
      pa0[nt] = pack2h(p00, p01);
      pa1[nt] = pack2h(p10, p11);
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    l0 += s0; l1 += s1; m0 = mn0; m1 = mn1;

    // ---- PV: O[nt] += P x V-tile (transposed ldmatrix from row-major V) ----
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      const unsigned vrow = (unsigned)(ks * 8 + lanerow);
      const unsigned va = vs_base + (vrow * 72u + (unsigned)(lanegrp * 8)) * 2u;
      const unsigned vb = vs_base + (vrow * 72u + (unsigned)((lanegrp + 4) * 8)) * 2u;
      fmha_ldm_x4_trans(va, &b0, &b1, &b2, &b3);
      fmha_ldm_x4_trans(vb, &b4, &b5, &b6, &b7);
      mma1688(O[0], pa0[ks], pa1[ks], b0, O[0]);
      mma1688(O[1], pa0[ks], pa1[ks], b1, O[1]);
      mma1688(O[2], pa0[ks], pa1[ks], b2, O[2]);
      mma1688(O[3], pa0[ks], pa1[ks], b3, O[3]);
      mma1688(O[4], pa0[ks], pa1[ks], b4, O[4]);
      mma1688(O[5], pa0[ks], pa1[ks], b5, O[5]);
      mma1688(O[6], pa0[ks], pa1[ks], b6, O[6]);
      mma1688(O[7], pa0[ks], pa1[ks], b7, O[7]);
    }
    __syncthreads();
  }

  const float inv0 = 1.f / l0, inv1 = 1.f / l1;
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = nt * 8 + t * 2;
    if (r0 < Nq)
      *reinterpret_cast<unsigned int*>(out + ooff_h + (long long)r0 * son + c0) =
          pack2h(O[nt][0] * inv0, O[nt][1] * inv0);
    if (r1 < Nq)
      *reinterpret_cast<unsigned int*>(out + ooff_h + (long long)r1 * son + c0) =
          pack2h(O[nt][2] * inv1, O[nt][3] * inv1);
  }
}

extern "C" __global__ void __launch_bounds__(128)
fmha_f16_d64_fast64(const unsigned short* q, const unsigned short* k,
    const unsigned short* v, unsigned short* out,
    int B, int H, int Nq, int Nk, float scale,
    int sqb, int sqh, int sqn, int sqd,
    int skb, int skh, int skn, int skd,
    int svb, int svh, int svn, int svd,
    int sob, int soh, int son, int sod)
{
  fmha_body_fast<64, 128>(q, k, v, out, B, H, Nq, Nk, scale,
      sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sob, soh, son);
}

extern "C" __global__ void __launch_bounds__(256)
fmha_f16_d64_fast128(const unsigned short* q, const unsigned short* k,
    const unsigned short* v, unsigned short* out,
    int B, int H, int Nq, int Nk, float scale,
    int sqb, int sqh, int sqn, int sqd,
    int skb, int skh, int skn, int skd,
    int svb, int svh, int svn, int svd,
    int sob, int soh, int son, int sod)
{
  fmha_body_fast<128, 256>(q, k, v, out, B, H, Nq, Nk, scale,
      sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sob, soh, son);
}

// ---- v3: fused rotary + attention + gate_out (token-major output) ----
__device__ __forceinline__ unsigned fmha_rot_pair(unsigned v, float c, float s) {
  float2 a = unpack2h(v);
  return pack2h(a.x * c - a.y * s, a.y * c + a.x * s);
}

template<int BR, int THREADS>
__device__ __forceinline__ void fmha_body_fused_rope_gate(
    const unsigned short* q, const unsigned short* k, const unsigned short* v,
    const unsigned short* cos_tab, const unsigned short* sin_tab,
    const unsigned short* gates, unsigned short* out,
    int B, int H, int Nq, int Nk, float scale,
    int sqb, int sqh, int sqn,
    int skb, int skh, int skn,
    int svb, int svh, int svn,
    int sob, int soh, int son,
    int gb, int gn, int gh)
{
  __shared__ __align__(16) unsigned short Ks[64][72];
  __shared__ __align__(16) unsigned short Vs[64][72];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int bh = blockIdx.y;
  const int b = bh / H;
  const int h = bh - b * H;
  const int qbase = blockIdx.x * BR;
  const int r0 = qbase + warp * 16 + g;
  const int r1 = r0 + 8;
  const long long qoff_h = (long long)b * sqb + (long long)h * sqh;
  const long long koff_h = (long long)b * skb + (long long)h * skh;
  const long long voff_h = (long long)b * svb + (long long)h * svh;
  const long long ooff_h = (long long)b * sob + (long long)h * soh;

  unsigned int qa0[8], qa1[8];
  #pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    const int d = ks * 8 + t * 2;
    const int p = ks * 4 + t;
    if (r0 < Nq) {
      unsigned int v0 = *reinterpret_cast<const unsigned int*>(
          q + qoff_h + (long long)r0 * sqn + d);
      const float c = h2f(cos_tab[r0 * 32 + p]);
      const float s_ = h2f(sin_tab[r0 * 32 + p]);
      qa0[ks] = fmha_rot_pair(v0, c, s_);
    } else {
      qa0[ks] = 0u;
    }
    if (r1 < Nq) {
      unsigned int v1 = *reinterpret_cast<const unsigned int*>(
          q + qoff_h + (long long)r1 * sqn + d);
      const float c = h2f(cos_tab[r1 * 32 + p]);
      const float s_ = h2f(sin_tab[r1 * 32 + p]);
      qa1[ks] = fmha_rot_pair(v1, c, s_);
    } else {
      qa1[ks] = 0u;
    }
  }

  float O[8][4];
  #pragma unroll
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 4; ++j) O[i][j] = 0.f;
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

  const unsigned ks_base = fmha_smem_u32(&Ks[0][0]);
  const unsigned vs_base = fmha_smem_u32(&Vs[0][0]);

  for (int kbase = 0; kbase < Nk; kbase += 64) {
    #pragma unroll
    for (int i = 0; i < 512 / THREADS; ++i) {
      const int c = tid + i * THREADS;
      const int row = c >> 3;
      const int col8 = (c & 7) * 8;
      const int gk = kbase + row;
      uint4 kv = make_uint4(0u, 0u, 0u, 0u);
      uint4 vv = kv;
      if (gk < Nk) {
        kv = *reinterpret_cast<const uint4*>(
            k + koff_h + (long long)gk * skn + col8);
        vv = *reinterpret_cast<const uint4*>(
            v + voff_h + (long long)gk * svn + col8);
        const int p0 = col8 >> 1;
        const float c0 = h2f(cos_tab[gk * 32 + p0 + 0]);
        const float s0 = h2f(sin_tab[gk * 32 + p0 + 0]);
        const float c1 = h2f(cos_tab[gk * 32 + p0 + 1]);
        const float s1 = h2f(sin_tab[gk * 32 + p0 + 1]);
        const float c2 = h2f(cos_tab[gk * 32 + p0 + 2]);
        const float s2 = h2f(sin_tab[gk * 32 + p0 + 2]);
        const float c3 = h2f(cos_tab[gk * 32 + p0 + 3]);
        const float s3 = h2f(sin_tab[gk * 32 + p0 + 3]);
        kv.x = fmha_rot_pair(kv.x, c0, s0);
        kv.y = fmha_rot_pair(kv.y, c1, s1);
        kv.z = fmha_rot_pair(kv.z, c2, s2);
        kv.w = fmha_rot_pair(kv.w, c3, s3);
      }
      *reinterpret_cast<uint4*>(&Ks[row][col8]) = kv;
      *reinterpret_cast<uint4*>(&Vs[row][col8]) = vv;
    }
    __syncthreads();

    float S[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
      for (int j = 0; j < 4; ++j) S[i][j] = 0.f;
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      const int lanegrp = lane >> 3;
      const int lanerow = lane & 7;
      const unsigned ro0 = (unsigned)((lanegrp * 8 + lanerow) * 72 + ks * 8) * 2u;
      const unsigned ro1 = (unsigned)(((lanegrp + 4) * 8 + lanerow) * 72 + ks * 8) * 2u;
      fmha_ldm_x4(ks_base + ro0, &b0, &b1, &b2, &b3);
      fmha_ldm_x4(ks_base + ro1, &b4, &b5, &b6, &b7);
      mma1688(S[0], qa0[ks], qa1[ks], b0, S[0]);
      mma1688(S[1], qa0[ks], qa1[ks], b1, S[1]);
      mma1688(S[2], qa0[ks], qa1[ks], b2, S[2]);
      mma1688(S[3], qa0[ks], qa1[ks], b3, S[3]);
      mma1688(S[4], qa0[ks], qa1[ks], b4, S[4]);
      mma1688(S[5], qa0[ks], qa1[ks], b5, S[5]);
      mma1688(S[6], qa0[ks], qa1[ks], b6, S[6]);
      mma1688(S[7], qa0[ks], qa1[ks], b7, S[7]);
    }

    float mx0 = -1e30f, mx1 = -1e30f;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = nt * 8 + t * 2;
      const int gk0 = kbase + c0;
      if (gk0 >= Nk) { S[nt][0] = -1e30f; S[nt][2] = -1e30f; }
      if (gk0 + 1 >= Nk) { S[nt][1] = -1e30f; S[nt][3] = -1e30f; }
      S[nt][0] *= scale; S[nt][1] *= scale;
      S[nt][2] *= scale; S[nt][3] *= scale;
      mx0 = fmaxf(mx0, fmaxf(S[nt][0], S[nt][1]));
      mx1 = fmaxf(mx1, fmaxf(S[nt][2], S[nt][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
    const float al0 = expf(m0 - mn0), al1 = expf(m1 - mn1);
    l0 *= al0; l1 *= al1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      O[i][0] *= al0; O[i][1] *= al0;
      O[i][2] *= al1; O[i][3] *= al1;
    }
    float s0 = 0.f, s1 = 0.f;
    unsigned int pa0[8], pa1[8];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float p00 = expf(S[nt][0] - mn0), p01 = expf(S[nt][1] - mn0);
      const float p10 = expf(S[nt][2] - mn1), p11 = expf(S[nt][3] - mn1);
      s0 += p00 + p01; s1 += p10 + p11;
      pa0[nt] = pack2h(p00, p01);
      pa1[nt] = pack2h(p10, p11);
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
    s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
    l0 += s0; l1 += s1; m0 = mn0; m1 = mn1;

    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      unsigned b0, b1, b2, b3, b4, b5, b6, b7;
      const int lanegrp = lane >> 3;
      const int lanerow = lane & 7;
      const unsigned vrow = (unsigned)(ks * 8 + lanerow);
      const unsigned va = vs_base + (vrow * 72u + (unsigned)(lanegrp * 8)) * 2u;
      const unsigned vb = vs_base + (vrow * 72u + (unsigned)((lanegrp + 4) * 8)) * 2u;
      fmha_ldm_x4_trans(va, &b0, &b1, &b2, &b3);
      fmha_ldm_x4_trans(vb, &b4, &b5, &b6, &b7);
      mma1688(O[0], pa0[ks], pa1[ks], b0, O[0]);
      mma1688(O[1], pa0[ks], pa1[ks], b1, O[1]);
      mma1688(O[2], pa0[ks], pa1[ks], b2, O[2]);
      mma1688(O[3], pa0[ks], pa1[ks], b3, O[3]);
      mma1688(O[4], pa0[ks], pa1[ks], b4, O[4]);
      mma1688(O[5], pa0[ks], pa1[ks], b5, O[5]);
      mma1688(O[6], pa0[ks], pa1[ks], b6, O[6]);
      mma1688(O[7], pa0[ks], pa1[ks], b7, O[7]);
    }
    __syncthreads();
  }

  const float inv0 = 1.f / l0, inv1 = 1.f / l1;
  float g0 = 1.f, g1 = 1.f;
  if (r0 < Nq) {
    const float raw = h2f(gates[(long long)b * gb + (long long)r0 * gn + (long long)h * gh]);
    g0 = 1.f / (1.f + __expf(-raw));
  }
  if (r1 < Nq) {
    const float raw = h2f(gates[(long long)b * gb + (long long)r1 * gn + (long long)h * gh]);
    g1 = 1.f / (1.f + __expf(-raw));
  }
  #pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = nt * 8 + t * 2;
    if (r0 < Nq) {
      const float o00 = h2f(f2h(O[nt][0] * inv0)) * g0;
      const float o01 = h2f(f2h(O[nt][1] * inv0)) * g0;
      *reinterpret_cast<unsigned int*>(out + ooff_h + (long long)r0 * son + c0) =
          pack2h(o00, o01);
    }
    if (r1 < Nq) {
      const float o10 = h2f(f2h(O[nt][2] * inv1)) * g1;
      const float o11 = h2f(f2h(O[nt][3] * inv1)) * g1;
      *reinterpret_cast<unsigned int*>(out + ooff_h + (long long)r1 * son + c0) =
          pack2h(o10, o11);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128)
fmha_f16_d64_fused64(const unsigned short* q, const unsigned short* k,
    const unsigned short* v, const unsigned short* cos_tab,
    const unsigned short* sin_tab, const unsigned short* gates,
    unsigned short* out,
    int B, int H, int Nq, int Nk, float scale,
    int sqb, int sqh, int sqn,
    int skb, int skh, int skn,
    int svb, int svh, int svn,
    int sob, int soh, int son,
    int gb, int gn, int gh)
{
  fmha_body_fused_rope_gate<64, 128>(q, k, v, cos_tab, sin_tab, gates, out,
      B, H, Nq, Nk, scale,
      sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sob, soh, son, gb, gn, gh);
}

extern "C" __global__ void __launch_bounds__(256)
fmha_f16_d64_fused128(const unsigned short* q, const unsigned short* k,
    const unsigned short* v, const unsigned short* cos_tab,
    const unsigned short* sin_tab, const unsigned short* gates,
    unsigned short* out,
    int B, int H, int Nq, int Nk, float scale,
    int sqb, int sqh, int sqn,
    int skb, int skh, int skn,
    int svb, int svh, int svn,
    int sob, int soh, int son,
    int gb, int gn, int gh)
{
  fmha_body_fused_rope_gate<128, 256>(q, k, v, cos_tab, sin_tab, gates, out,
      B, H, Nq, Nk, scale,
      sqb, sqh, sqn, skb, skh, skn, svb, svh, svn, sob, soh, son, gb, gn, gh);
}
'''


def _ensure():
    global _INIT_TRIED, _OK, _MOD
    if _DISABLED:
        return False
    if _INIT_TRIED:
        return _OK
    _INIT_TRIED = True
    try:
        if not torch.cuda.is_available():
            return False
        torch.cuda.init()
        _setup_api()
        prog = ctypes.c_void_p()
        ck = _nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog), _CUDA_SRC.encode(), b"nvk_msst_fast.cu", 0, None, None
        )
        if ck:
            raise RuntimeError(f"nvrtcCreateProgram failed: {ck}")
        opts = [b"--gpu-architecture=sm_75", b"--std=c++17"]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        ck = _nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
        lsize = ctypes.c_size_t()
        _nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(lsize))
        log = ctypes.create_string_buffer(max(1, lsize.value))
        _nvrtc.nvrtcGetProgramLog(prog, log)
        if _DEBUG and log.value.strip():
            print("[nvk_msst_fast] nvrtc:", log.value.decode(errors="replace"), flush=True)
        if ck:
            raise RuntimeError(f"nvrtcCompileProgram failed: {ck}")
        csize = ctypes.c_size_t()
        ck = _nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(csize))
        if ck:
            raise RuntimeError(f"nvrtcGetCUBINSize failed: {ck}")
        cubin = ctypes.create_string_buffer(csize.value)
        ck = _nvrtc.nvrtcGetCUBIN(prog, cubin)
        if ck:
            raise RuntimeError(f"nvrtcGetCUBIN failed: {ck}")
        try:
            _nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        except Exception:
            pass
        mod = ctypes.c_void_p()
        _cu_check(_cuda.cuModuleLoadData(ctypes.byref(mod), cubin.raw[:csize.value]), "cuModuleLoadData")
        for name in ("rotary_qkv_f16", "rmsnorm_384_f16", "fmha_f16_d64", "gate_out_f16",
                     "fmha_f16_d64_fast64", "fmha_f16_d64_fast128",
                     "fmha_f16_d64_fused64", "fmha_f16_d64_fused128"):
            fn = ctypes.c_void_p()
            _cu_check(_cuda.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), f"get {name}")
            _FUNCS[name] = fn
        _MOD = mod
        _OK = True
        if _DEBUG:
            print("[nvk_msst_fast] custom kernels ready", flush=True)
    except Exception as ex:  # pragma: no cover
        _OK = False
        if _DEBUG:
            print(f"[nvk_msst_fast] disabled: {type(ex).__name__}: {ex}", flush=True)
    return _OK


def available():
    return _ensure()


def _launch(name, grid, block, args):
    n = len(args)
    params = (ctypes.c_void_p * n)()
    refs = []
    for i, a in enumerate(args):
        if isinstance(a, ctypes.c_void_p):
            v = a
        elif isinstance(a, int):
            v = ctypes.c_int(a)
        elif isinstance(a, float):
            v = ctypes.c_float(a)
        elif isinstance(a, torch.Tensor):
            v = ctypes.c_void_p(a.data_ptr())
        else:
            raise TypeError(type(a))
        refs.append(v)
        params[i] = ctypes.cast(ctypes.byref(v), ctypes.c_void_p)
    stream = torch.cuda.current_stream().cuda_stream
    gx, gy, gz = grid
    _cu_check(
        _cuda.cuLaunchKernel(_FUNCS[name], gx, gy, gz, block, 1, 1, 0,
                             ctypes.c_void_p(stream), params, None),
        name,
    )


def rmsnorm_384_f16(x, gamma):
    if not _ensure():
        return None
    if (
        x.dtype != torch.float16 or not x.is_contiguous()
        or x.shape[-1] != 384 or x.numel() == 0
        or gamma.dtype != torch.float32 or not gamma.is_contiguous()
        or gamma.numel() != 384 or gamma.device != x.device
    ):
        return None
    try:
        out = torch.empty_like(x)
        rows = x.numel() // 384
        rows_per_block = 4
        grid = ((rows + rows_per_block - 1) // rows_per_block, 1, 1)
        _launch("rmsnorm_384_f16", grid, 96, [x, out, gamma, rows, rows_per_block, 1e-12])
        return out
    except Exception as ex:  # pragma: no cover
        if _DEBUG:
            print(f"[nvk_msst_fast] rmsnorm fallback: {ex}", flush=True)
        return None


def get_rotary_cos_sin(rot, seq_len, device):
    cache = getattr(rot, "_nvk_fast_rot_tables", None)
    if cache is None:
        cache = {}
        rot._nvk_fast_rot_tables = cache
    key = (int(seq_len), str(device))
    ent = cache.get(key)
    if ent is not None:
        return ent
    freqs = rot.forward(
        lambda: rot.get_seq_pos(seq_len, device=device, dtype=torch.float16, offset=0),
        cache_key=f"freqs:{seq_len}|offset:0",
    ).to(torch.float16)
    base = freqs[:, 0::2]
    cos = torch.cos(base).contiguous().half()
    sin = torch.sin(base).contiguous().half()
    ent = (cos, sin)
    cache[key] = ent
    return ent


def rotary_qkv_inplace(qkv, batch, seq_len, heads, cos, sin):
    if not _ensure():
        return False
    if (
        qkv.dtype != torch.float16 or not qkv.is_contiguous()
        or qkv.ndim != 3
        or qkv.shape[0] != batch or qkv.shape[1] != seq_len
        or qkv.shape[2] != 3 * heads * 64
        or heads > 32
        or cos.dtype != torch.float16 or sin.dtype != torch.float16
        or not cos.is_contiguous() or not sin.is_contiguous()
        or cos.shape != (seq_len, 32) or sin.shape != (seq_len, 32)
    ):
        return False
    try:
        rows_per_block = 4
        grid = (seq_len, (batch + rows_per_block - 1) // rows_per_block, 1)
        _launch("rotary_qkv_f16", grid, heads * 32,
                [qkv, cos, sin, batch, seq_len, heads, rows_per_block])
        return True
    except Exception as ex:  # pragma: no cover
        if _DEBUG:
            print(f"[nvk_msst_fast] rotary fallback: {ex}", flush=True)
        return False

def attention_f16_d64(q, k, v, scale):
    if not _ensure():
        return None
    try:
        if (
            q.is_cuda and k.is_cuda and v.is_cuda
            and q.dtype == torch.float16 and k.dtype == torch.float16 and v.dtype == torch.float16
            and q.ndim == 4 and k.ndim == 4 and v.ndim == 4
            and q.shape == k.shape == v.shape
            and q.shape[-1] == 64
            and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
            and q.shape[0] > 0 and q.shape[1] > 0 and q.shape[2] > 0
        ):
            B, H, Nq, _ = q.shape
            Nk = k.shape[2]
            out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
            args = [q, k, v, out, int(B), int(H), int(Nq), int(Nk), float(scale)]
            args += list(q.stride()) + list(k.stride()) + list(v.stride()) + list(out.stride())
            fast_ok = (
                os.environ.get("NVK_MSST_FMHA_V2", "1") != "0"
                and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
                and all(s % 8 == 0 for s in (q.stride(0), q.stride(1), q.stride(2),
                                             k.stride(0), k.stride(1), k.stride(2),
                                             v.stride(0), v.stride(1), v.stride(2)))
                and all(s % 2 == 0 for s in out.stride()[:3])
            )
            if fast_ok:
                if Nq > 64:
                    _launch("fmha_f16_d64_fast128", ((Nq + 127) // 128, B * H, 1), 256, args)
                else:
                    _launch("fmha_f16_d64_fast64", ((Nq + 63) // 64, B * H, 1), 128, args)
            else:
                _launch("fmha_f16_d64", ((Nq + 63) // 64, B * H, 1), 128, args)
            return out
    except Exception as ex:  # pragma: no cover
        if _DEBUG:
            print(f"[nvk_msst_fast] fmha fallback: {ex}", flush=True)
    return None


def attention_f16_d64_fused(q, k, v, scale, cos, sin, gates):
    """Fused rotary(q/k) + FMHA + sigmoid gate + head merge -> (B, Nq, H*64)."""
    if not _ensure():
        return None
    if os.environ.get("NVK_MSST_FUSED_ATTN", "1") == "0":
        return None
    try:
        if not (
            q.is_cuda and k.is_cuda and v.is_cuda and cos.is_cuda and sin.is_cuda and gates.is_cuda
            and q.dtype == torch.float16 and k.dtype == torch.float16 and v.dtype == torch.float16
            and cos.dtype == torch.float16 and sin.dtype == torch.float16 and gates.dtype == torch.float16
            and q.ndim == 4 and k.ndim == 4 and v.ndim == 4
            and q.shape == k.shape == v.shape
            and q.shape[-1] == 64
            and q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
            and gates.ndim == 3 and gates.stride(-1) == 1
            and q.shape[0] > 0 and q.shape[1] > 0 and q.shape[2] > 0
        ):
            return None
        B, H, Nq, _ = q.shape
        Nk = k.shape[2]
        if Nq != Nk or gates.shape != (B, Nq, H):
            return None
        if cos.shape != (Nq, 32) or sin.shape != (Nq, 32) or not cos.is_contiguous() or not sin.is_contiguous():
            return None
        if not all(s % 8 == 0 for s in (q.stride(0), q.stride(1), q.stride(2),
                                        k.stride(0), k.stride(1), k.stride(2),
                                        v.stride(0), v.stride(1), v.stride(2))):
            return None
        out = torch.empty((B, Nq, H * 64), dtype=torch.float16, device=q.device)
        gb, gn, gh = int(gates.stride(0)), int(gates.stride(1)), int(gates.stride(2))
        # token-major output layout: out[b, n, h*64 + d]
        args = [q, k, v, cos, sin, gates, out,
                int(B), int(H), int(Nq), int(Nk), float(scale)]
        args += list(q.stride()[:3]) + list(k.stride()[:3]) + list(v.stride()[:3])
        args += [int(Nq * H * 64), 64, int(H * 64)]
        args += [gb, gn, gh]
        if Nq > 64:
            _launch("fmha_f16_d64_fused128", ((Nq + 127) // 128, B * H, 1), 256, args)
        else:
            _launch("fmha_f16_d64_fused64", ((Nq + 63) // 64, B * H, 1), 128, args)
        return out
    except Exception as ex:  # pragma: no cover
        if _DEBUG:
            print(f"[nvk_msst_fast] fused attention fallback: {ex}", flush=True)
        return None


def gate_out_f16(out, gates):
    """(B,H,N,64) fp16 * sigmoid(gates(B,N,H)) -> contiguous (B,N,H*64) fp16."""
    if not _ensure():
        return None
    if (
        out.is_cuda and gates.is_cuda
        and out.dtype == torch.float16 and gates.dtype == torch.float16
        and out.ndim == 4 and out.shape[-1] == 64
        and gates.ndim == 3 and gates.shape == (out.shape[0], out.shape[2], out.shape[1])
        and out.stride(-1) == 1 and out.stride(2) % 4 == 0
        and out.stride(1) % 4 == 0 and out.stride(0) % 4 == 0
        and out.numel() > 0
    ):
        try:
            B, H, N, _ = out.shape
            y = torch.empty((B, N, H * 64), dtype=torch.float16, device=out.device)
            _launch("gate_out_f16", (B * N, 1, 1), 128,
                    [out, gates, y, int(B), int(N), int(H),
                     int(out.stride(0)), int(out.stride(1)), int(out.stride(2)),
                     int(gates.stride(0)), int(gates.stride(1)), int(gates.stride(2))])
            return y
        except Exception as ex:  # pragma: no cover
            if _DEBUG:
                print(f"[nvk_msst_fast] gate_out fallback: {ex}", flush=True)
    return None
