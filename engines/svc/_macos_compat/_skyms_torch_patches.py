"""SV-SVC macOS 兼容层：启动时自动生效的补丁。

1) 默认让 torch 的 RNN 模块（GRU/LSTM）走快速兼容路径而不是 cuDNN；
   cuDNN RNN 现已支持多层/双向/GRU/RELU，可通过环境变量
   `SKYMS_NATIVE_CUDNN_RNN=1` 切到原生 cuDNN RNN 路径（保留作回退/对比）。
2) 原生 GRU 在 CUDA 上是"每步一个 kernel"的实现，RMVPE 的 2 层 BiGRU
   跑 1000 帧要 3.5 秒。这里给 nn.GRU 加一条等价快路径：输入投影一次性
   大 GEMM 算完，时间轴上只重算 h@W_hh^T 与门控。数学与 torch 原生 GRU
   同一公式（r/z/n 顺序、h'=(1-z)*n+z*h），只是累加顺序不同。
   NVK_FAST_GRU=0 可关掉，回落原生实现；SKYMS_NATIVE_CUDNN_RNN=1
   则整体交给 cuDNN RNN 原生实现。

卷积等其它算子仍走 cuDNN，不受影响。
"""

import os  # noqa: E402

import torch  # noqa: E402
import torch.nn.modules.rnn as _rnn_mod  # noqa: E402

# 1) 默认不再尝试把 RNN 权重拍平成 cuDNN 的连续块；
#    设置 SKYMS_NATIVE_CUDNN_RNN=1 时走原生 cuDNN RNN 路径。
_NATIVE_CUDNN_RNN = (os.environ.get("SKYMS_NATIVE_CUDNN_RNN") or os.environ.get("MSST_SVC_NATIVE_CUDNN_RNN", "0")) == "1"
if not _NATIVE_CUDNN_RNN:
    torch._use_cudnn_rnn_flatten_weight = lambda: False  # type: ignore[attr-defined]

_FAST_GRU = os.environ.get("NVK_FAST_GRU", "1") != "0"

try:  # 自研顺序 GRU kernel（可选，缺失就退回纯 torch 实现）
    from _macos_compat import gru_cuda as _gru_kernel
except Exception:  # pragma: no cover
    _gru_kernel = None


def _gru_math(self, x, hx):
    """torch.nn.GRU 的等价实现：输入投影一次算完，时间轴上只做循环部分。"""
    batch_first = self.batch_first
    if not batch_first:
        x = x.transpose(0, 1)
    B, T, _ = x.shape
    H = self.hidden_size
    D = 2 if self.bidirectional else 1
    L = self.num_layers
    if hx is None:
        hid = [[x.new_zeros(B, H) for _ in range(D)] for _ in range(L)]
    else:
        hid = [[hx[l * D + d] for d in range(D)] for l in range(L)]

    layer_in = x
    for l in range(L):
        outs = []
        for d, sfx in enumerate(("", "_reverse") if D == 2 else ("",)):
            w_ih = getattr(self, "weight_ih_l%d%s" % (l, sfx))
            w_hh = getattr(self, "weight_hh_l%d%s" % (l, sfx))
            b_ih = getattr(self, "bias_ih_l%d%s" % (l, sfx))
            b_hh = getattr(self, "bias_hh_l%d%s" % (l, sfx))

            proj = torch.matmul(layer_in, w_ih.t())
            proj.add_(b_ih)
            w_hh_t = w_hh.t().contiguous()

            h = hid[l][d]
            if B == 1 and _gru_kernel is not None and _gru_kernel.available(H):
                # 顺序部分交给一个 kernel 跑完整条时间轴（_macos_compat/gru/gru_seq.cu）
                seq = _gru_kernel.run(proj[0], w_hh_t, b_hh, bool(sfx))
                out = seq.unsqueeze(0)
                hid[l][d] = seq[-1:].clone()
                outs.append(out)
                continue
            out = torch.empty(B, T, H, dtype=layer_in.dtype, device=layer_in.device)
            steps = range(T - 1, -1, -1) if sfx else range(T)
            for t in steps:
                gi = proj[:, t]
                gh = torch.addmm(b_hh, h, w_hh_t)      # h @ W_hh^T + b_hh
                r = torch.sigmoid(gi[:, :H] + gh[:, :H])
                z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
                n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
                h = torch.addcmul(n, z, h - n)         # (1-z)*n + z*h
                out[:, t] = h
            hid[l][d] = h
            outs.append(out)
        layer_in = torch.cat(outs, dim=2) if D == 2 else outs[0]

    if not batch_first:
        layer_in = layer_in.transpose(0, 1)
    hx_out = torch.stack([hid[l][d] for l in range(L) for d in range(D)])
    return layer_in, hx_out


def _gru_usable(self, input, hx):
    if not _FAST_GRU or not input.is_cuda or input.dtype != torch.float32:
        return False
    if input.dim() != 3 or getattr(self, "proj_size", 0):
        return False
    if self.dropout not in (0, 0.0):
        return False
    return True


def _wrap(cls):
    if _NATIVE_CUDNN_RNN:
        return
    original = cls.__dict__.get("forward")
    if original is None or getattr(original, "_nvk_native_rnn", False):
        return

    def forward(self, input, hx=None, _original=original):
        if _gru_usable(self, input, hx):
            try:
                with torch.backends.cudnn.flags(enabled=False):
                    return _gru_math(self, input, hx)
            except Exception:
                pass
        with torch.backends.cudnn.flags(enabled=False):
            return _original(self, input, hx)

    forward._nvk_native_rnn = True
    cls.forward = forward


for _name in ("RNNBase", "RNN", "LSTM", "GRU"):
    _cls = getattr(_rnn_mod, _name, None)
    if isinstance(_cls, type):
        _wrap(_cls)