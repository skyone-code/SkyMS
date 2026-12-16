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
        for name in ("rotary_qkv_f16", "rmsnorm_384_f16", "fmha_f16_d64"):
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
            _launch("fmha_f16_d64", ((Nq + 63) // 64, B * H, 1), 128, args)
            return out
    except Exception as ex:  # pragma: no cover
        if _DEBUG:
            print(f"[nvk_msst_fast] fmha fallback: {ex}", flush=True)
    return None
