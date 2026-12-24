"""沿 dim=1（T 轴）的精确前缀和，走自研 cubin，用来替 aten 那条只开 B*D 个线程、
跨步串行扫的 scan_outer_dim。加法顺序与 aten 完全一致，所以结果逐位相同。
形状/类型不匹配或者库加载失败时返回 None，调用方退回 torch.cumsum。"""
import ctypes
import os

import torch

# CUDA 用户态根目录（libfastscan_nvk.dylib 与 sm_75 cubin 随 userland 安装）
_RT = os.environ.get("NVK_RUNTIME_DIR") or os.path.expanduser(
    "/Library/SkyOneCode/cuda-sm75")
_LIB_PATH = os.environ.get("NVK_FASTSCAN_LIB") or os.path.join(_RT, "lib", "libfastscan_nvk.dylib")
_CUBIN_PATH = os.environ.get("NVK_FASTSCAN_CUBIN") or os.path.join(
    _RT, "share", "nvk-cuda", "kernels", "macuda", "cumsum_dim1.sm_75.cubin")

_lib = None
_tried = False


def _load():
    global _lib, _tried
    if _tried:
        return _lib
    _tried = True
    try:
        lib = ctypes.CDLL(_LIB_PATH)
        lib.fastscan_init.argtypes = [ctypes.c_char_p]
        lib.fastscan_init.restype = ctypes.c_int
        lib.fastscan_cumsum.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong,
                                        ctypes.c_int, ctypes.c_longlong, ctypes.c_int,
                                        ctypes.c_void_p]
        lib.fastscan_cumsum.restype = ctypes.c_int
        if lib.fastscan_init(_CUBIN_PATH.encode()) != 0:
            return None
        _lib = lib
    except Exception:
        _lib = None
    return _lib


def cumsum_t(x):
    """返回与 torch.cumsum(x, 1) 逐位相同的张量；不适用时返回 None。"""
    if not torch.is_tensor(x) or not x.is_cuda or x.dim() != 3:
        return None
    # D == 1 时 aten 走的是 scan_innermost_dim（块内并行扫，舍入不同），不能替
    if not x.is_contiguous() or not (2 <= x.shape[-1] <= 16) or x.shape[1] < 2:
        return None
    if x.dtype not in (torch.float32, torch.float64):
        return None
    lib = _load()
    if lib is None:
        return None
    y = torch.empty_like(x)
    b, t, d = x.shape
    rc = lib.fastscan_cumsum(ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(y.data_ptr()),
                             ctypes.c_longlong(t), ctypes.c_int(d),
                             ctypes.c_longlong(b * d),
                             ctypes.c_int(1 if x.dtype == torch.float64 else 0),
                             ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if rc != 0:
        return None
    return y


def cumsum_dim1(x):
    """torch.cumsum(x, 1) 的替身，等价且（能走内核时）更快。"""
    y = cumsum_t(x)
    return torch.cumsum(x, 1) if y is None else y
