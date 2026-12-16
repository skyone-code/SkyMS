"""MSST macOS 兼容补丁（App 侧，系统 PyTorch 更新后可自动失效）。

系统 torch.cuda.graph_cache._istft_capture_safe 在 CUDA Graph 捕获期计算
n_frames 时误用了 spec.size(-2)（频率维），对 11s chunk（1101 帧）会得到
1025 帧，导致 MSST karaoke 阶段输出长度 451584 与窗口 485100 不匹配。
这里在旧版本存在该 bug 时用同等实现（仅将 size(-2) 改为 size(-1)）替换；
系统 graph_cache.py 修好后此补丁不生效。
"""
try:
    import inspect
    import textwrap
    import torch.cuda.graph_cache as _gc

    _src = textwrap.dedent(inspect.getsource(_gc._istft_capture_safe))
    if "n_frames = spec.size(-2)" in _src:
        _src = _src.replace("n_frames = spec.size(-2)", "n_frames = spec.size(-1)")
        _ns = dict(_gc.__dict__)
        exec(compile(_src, "<msst_graph_cache_fix>", "exec"), _ns)
        _gc._istft_capture_safe = _ns["_istft_capture_safe"]
except Exception:
    pass
