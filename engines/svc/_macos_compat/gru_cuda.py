"""用自研 cubin（_macos_compat/gru/gru_seq.cu）跑单块顺序 GRU。

torch 原生 GRU 在 CUDA 上是"每步一个 kernel"（本栈每次启动约 10 微秒），
RMVPE 的 2 层 BiGRU 1000 帧要 3.5 秒。这里把输入投影留给 torch 一次大 GEMM，
顺序部分交给一个 kernel 跑完整条时间轴：数学与 torch 原生 GRU 相同
（r/z/n 顺序、n=tanh(W_in x + r*(W_hn h))、h=(1-z)*n+z*h），只是累加顺序与
exp/tanh 走 ex2.approx 近似。

驱动接口走 libcuda 的主上下文（cudart 用的就是它），所以 tensor 指针可以直接传。
"""

import ctypes
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_CUBIN = os.path.join(_HERE, "gru", "gru_seq.sm_75.cubin")
_LIB_CANDIDATES = [
    os.path.expanduser("/Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib"),
    os.path.expanduser("~/nvidia-macos/90-共享/runtime/sm75/lib/libcuda_nvk.dylib"),
]

_lib = None
_fn = None
_state = "new"


def _init():
    global _lib, _fn, _state
    if _state != "new":
        return _state == "ok"
    _state = "failed"
    path = next((p for p in _LIB_CANDIDATES if os.path.exists(p)), None)
    if path is None or not os.path.exists(_CUBIN):
        return False
    try:
        lib = ctypes.CDLL(path)
        lib.cuInit.argtypes, lib.cuInit.restype = [ctypes.c_uint], ctypes.c_int
        lib.cuDeviceGet.argtypes, lib.cuDeviceGet.restype = [ctypes.POINTER(ctypes.c_int),
                                                             ctypes.c_int], ctypes.c_int
        lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int
        lib.cuCtxSetCurrent.argtypes, lib.cuCtxSetCurrent.restype = [ctypes.c_void_p], ctypes.c_int
        lib.cuModuleLoadData.restype = ctypes.c_int
        lib.cuModuleGetFunction.restype = ctypes.c_int
        if lib.cuInit(0) != 0:
            return False
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            return False
        ctx = ctypes.c_void_p()
        if lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev) != 0:
            return False
        # 让 torch 先建好张量/上下文，再把自己的模块挂在同一个主上下文上
        torch.zeros(1, device="cuda")
        if lib.cuCtxSetCurrent(ctx) != 0:
            return False
        lib.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        mod = ctypes.c_void_p()
        if lib.cuModuleLoadData(ctypes.byref(mod), open(_CUBIN, "rb").read()) != 0:
            return False
        lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                            ctypes.c_char_p]
        fn = ctypes.c_void_p()
        if lib.cuModuleGetFunction(ctypes.byref(fn), mod, b"gru_seq_f32") != 0:
            return False
        lib.cuLaunchKernel.restype = ctypes.c_int
        _lib, _fn, _state = lib, fn, "ok"
        return True
    except Exception:
        return False


def available(H):
    return H <= 1024 and _init()


def run(proj, w_hh, b_hh, reverse):
    """proj: (T, 3H)（已含 b_ih）→ 返回 (T, H)。"""
    T, H3 = proj.shape
    H = H3 // 3
    if not _init():
        raise RuntimeError("gru_cuda unavailable")
    out = torch.empty(T, H, dtype=proj.dtype, device=proj.device)
    args = [ctypes.c_void_p(proj.data_ptr()), ctypes.c_void_p(w_hh.data_ptr()),
            ctypes.c_void_p(b_hh.data_ptr()), ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(T), ctypes.c_int(H), ctypes.c_int(1 if reverse else 0)]
    params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
                                             for a in args])
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = _lib.cuLaunchKernel(_fn, 1, 1, 1, H, 1, 1, 0, stream, params, None)
    if rc != 0:
        raise RuntimeError("gru_seq launch failed: %d" % rc)
    if os.environ.get("NVK_GRU_DEBUG") and not getattr(run, "_logged", False):
        run._logged = True
        import sys
        sys.stderr.write("gru_seq: T=%d H=%d rev=%d\n" % (T, H, 1 if reverse else 0))
    return out