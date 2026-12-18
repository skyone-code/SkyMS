from functools import partial
import os

import torch
from torch import nn, einsum, Tensor
from torch.nn import Module, ModuleList
import torch.nn.functional as F

from models.bs_roformer.attend import Attend
try:
    from models.bs_roformer.attend_sage import Attend as AttendSage
except:
    pass
from torch.utils.checkpoint import checkpoint

from beartype.typing import Tuple, Optional, List, Callable
from beartype import beartype

from rotary_embedding_torch import RotaryEmbedding

try:
    from models.bs_roformer import nvk_fast_ops as _nvk_fast_ops
except Exception:
    _nvk_fast_ops = None
_ATTN_FAST_STATS = [0, 0]

from einops import rearrange, pack, unpack, reduce, repeat
from einops.layers.torch import Rearrange

from librosa import filters


# helper functions

def exists(val):
    return val is not None


def default(v, d):
    return v if exists(v) else d


def pack_one(t, pattern):
    return pack([t], pattern)


def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]


def pad_at_dim(t, pad, dim=-1, value=0.):
    dims_from_right = (- dim - 1) if dim < 0 else (t.ndim - dim - 1)
    zeros = ((0, 0) * dims_from_right)
    return F.pad(t, (*zeros, *pad), value=value)


def l2norm(t):
    return F.normalize(t, dim=-1, p=2)


# norm

class RMSNorm(Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        if (
            _nvk_fast_ops is not None
            and x.is_cuda
            and x.dtype == torch.float16
            and x.is_contiguous()
            and x.shape[-1] == 384
            and not torch.is_grad_enabled()
            and torch.is_autocast_enabled()
        ):
            y = _nvk_fast_ops.rmsnorm_384_f16(x, self.gamma)
            if y is not None:
                return y
        return F.normalize(x, dim=-1) * self.scale * self.gamma


# attention

class FeedForward(Module):
    def __init__(
            self,
            dim,
            mult=4,
            dropout=0.
    ):
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(Module):
    def __init__(
            self,
            dim,
            heads=8,
            dim_head=64,
            dropout=0.,
            rotary_embed=None,
            flash=True,
            sage_attention=False,
    ):
        super().__init__()
        self.heads = heads
        self.scale = dim_head ** -0.5
        dim_inner = heads * dim_head

        self.rotary_embed = rotary_embed

        if sage_attention:
            self.attend = AttendSage(flash=flash, dropout=dropout)
        else:
            self.attend = Attend(flash=flash, dropout=dropout)
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)

        self.to_gates = nn.Linear(dim, heads)

        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout)
        )

    def _get_fused_qkv_gate_weight(self, x):
        if os.environ.get("NVK_MSST_FUSE_QKV_GATE", "1") == "0":
            return None
        if self.to_qkv.out_features != 3 * self.heads * 64 or self.to_qkv.weight.shape[1] != x.shape[-1]:
            return None
        cache = getattr(self, "_nvk_fused_qkv_gate_wb", None)
        if cache is not None and cache[0] == x.device:
            return cache[1], cache[2]
        try:
            with torch.no_grad():
                wqkv = self.to_qkv.weight.detach()
                if self.to_qkv.bias is not None:
                    bqkv = self.to_qkv.bias.detach()
                else:
                    bqkv = torch.zeros(wqkv.shape[0], dtype=wqkv.dtype, device=wqkv.device)
                wgate = self.to_gates.weight.detach()
                bgate = self.to_gates.bias.detach()
                if wgate.shape[1] != wqkv.shape[1]:
                    return None
                w = torch.cat([wqkv, wgate], dim=0).to(device=x.device, dtype=torch.float16).contiguous()
                b = torch.cat([bqkv, bgate], dim=0).to(device=x.device, dtype=torch.float16).contiguous()
            self._nvk_fused_qkv_gate_wb = (x.device, w, b)
            return w, b
        except Exception:
            return None

    def forward(self, x):
        x = self.norm(x)
        gates = None
        fast_rot = False
        if (
            _nvk_fast_ops is not None
            and x.is_cuda
            and x.dtype == torch.float16
            and x.ndim == 3
            and x.is_contiguous()
            and not torch.is_grad_enabled()
        ):
            b, n, dim = x.shape
            wb = self._get_fused_qkv_gate_weight(x)
            if wb is not None:
                w, bias = wb
                fused_out = torch.nn.functional.linear(x, w, bias)
                H = self.heads
                row_stride = 3 * H * 64 + H
                strides_bt = fused_out.stride()
                qkv_off = fused_out.storage_offset()
                q_ = fused_out.as_strided((b, H, n, 64), (n * row_stride, 64, row_stride, 1), qkv_off)
                k_ = fused_out.as_strided((b, H, n, 64), (n * row_stride, 64, row_stride, 1), qkv_off + H * 64)
                v_ = fused_out.as_strided((b, H, n, 64), (n * row_stride, 64, row_stride, 1), qkv_off + 2 * H * 64)
                gates = fused_out.as_strided((b, n, H), (n * row_stride, row_stride, 1), qkv_off + 3 * H * 64)
                if self.rotary_embed is not None:
                    cos, sin = _nvk_fast_ops.get_rotary_cos_sin(self.rotary_embed, n, x.device)
                    fused = _nvk_fast_ops.attention_f16_d64_fused(
                        q_, k_, v_, self.scale, cos, sin, gates)
                    if fused is not None:
                        return self.to_out(fused)
                # fallback from strided views
                q = self.rotary_embed.rotate_queries_or_keys(q_) if exists(self.rotary_embed) else q_
                k = self.rotary_embed.rotate_queries_or_keys(k_) if exists(self.rotary_embed) else k_
                out = self.attend(q, k, v_)
                out = out * rearrange(gates, 'b n h -> b h n 1').sigmoid()
                out = rearrange(out, 'b h n d -> b n (h d)')
                return self.to_out(out)

        qkv = self.to_qkv(x)
        if (
            _nvk_fast_ops is not None
            and qkv.is_cuda
            and qkv.dtype == torch.float16
            and qkv.ndim == 3
            and not torch.is_grad_enabled()
        ):
            b, n, dim3 = qkv.shape
            if dim3 % (3 * self.heads) == 0:
                dim_head = dim3 // (3 * self.heads)
                if dim_head == 64:
                    if self.rotary_embed is not None:
                        gates = self.to_gates(x)
                        q4 = qkv.unflatten(-1, (3, self.heads, 64)).permute(2, 0, 3, 1, 4)
                        q_, k_, v_ = q4[0], q4[1], q4[2]
                        cos, sin = _nvk_fast_ops.get_rotary_cos_sin(self.rotary_embed, n, qkv.device)
                        fused = _nvk_fast_ops.attention_f16_d64_fused(
                            q_, k_, v_, self.scale, cos, sin, gates)
                        if fused is not None:
                            return self.to_out(fused)
                    if qkv.is_contiguous():
                        cos, sin = _nvk_fast_ops.get_rotary_cos_sin(self.rotary_embed, n, qkv.device)
                        fast_rot = _nvk_fast_ops.rotary_qkv_inplace(qkv, b, n, self.heads, cos, sin)

        q, k, v = rearrange(qkv, 'b n (qkv h d) -> qkv b h n d', qkv=3, h=self.heads)

        if exists(self.rotary_embed) and not fast_rot:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)

        # NVK custom HMMA kernel (v2: vectorized ldmatrix + uint4 staging) is
        # faster than the SDPA path for both time (Nq=801) and freq (Nq=60)
        # shapes; fall back to Attend when it is unavailable.
        out = None
        if (
            _nvk_fast_ops is not None
            and q.is_cuda
            and q.dtype == torch.float16
            and q.ndim == 4
            and q.shape[-1] == 64
            and q.shape[-2] >= 16
            and not torch.is_grad_enabled()
        ):
            out = _nvk_fast_ops.attention_f16_d64(q, k, v, self.scale)
        if out is None:
            out = self.attend(q, k, v)

        if gates is None:
            gates = self.to_gates(x)
        fast_gated = None
        if (
            _nvk_fast_ops is not None
            and out.is_cuda
            and out.dtype == torch.float16
            and gates.is_cuda
            and gates.dtype == torch.float16
            and out.ndim == 4
            and out.shape[-1] == 64
            and out.shape[1] == self.heads
            and gates.ndim == 3
            and gates.shape == (out.shape[0], out.shape[2], self.heads)
        ):
            fast_gated = _nvk_fast_ops.gate_out_f16(out, gates)
        if fast_gated is not None:
            return self.to_out(fast_gated)

        out = out * rearrange(gates, 'b n h -> b h n 1').sigmoid()

        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class LinearAttention(Module):
    """
    this flavor of linear attention proposed in https://arxiv.org/abs/2106.09681 by El-Nouby et al.
    """

    @beartype
    def __init__(
            self,
            *,
            dim,
            dim_head=32,
            heads=8,
            scale=8,
            flash=False,
            dropout=0.,
            sage_attention=False
    ):
        super().__init__()
        dim_inner = dim_head * heads
        self.norm = RMSNorm(dim)

        self.to_qkv = nn.Sequential(
            nn.Linear(dim, dim_inner * 3, bias=False),
            Rearrange('b n (qkv h d) -> qkv b h d n', qkv=3, h=heads)
        )

        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))

        if sage_attention:
            self.attend = AttendSage(
                scale=scale,
                dropout=dropout,
                flash=flash
            )
        else:
            self.attend = Attend(
                scale=scale,
                dropout=dropout,
                flash=flash
            )

        self.to_out = nn.Sequential(
            Rearrange('b h d n -> b n (h d)'),
            nn.Linear(dim_inner, dim, bias=False)
        )

    def forward(
            self,
            x
    ):
        x = self.norm(x)

        q, k, v = self.to_qkv(x)

        q, k = map(l2norm, (q, k))
        q = q * self.temperature.exp()

        out = self.attend(q, k, v)

        return self.to_out(out)


class Transformer(Module):
    def __init__(
            self,
            *,
            dim,
            depth,
            dim_head=64,
            heads=8,
            attn_dropout=0.,
            ff_dropout=0.,
            ff_mult=4,
            norm_output=True,
            rotary_embed=None,
            flash_attn=True,
            linear_attn=False,
            sage_attention=False,
    ):
        super().__init__()
        self.layers = ModuleList([])

        for _ in range(depth):
            if linear_attn:
                attn = LinearAttention(
                    dim=dim,
                    dim_head=dim_head,
                    heads=heads,
                    dropout=attn_dropout,
                    flash=flash_attn,
                    sage_attention=sage_attention
                )
            else:
                attn = Attention(
                    dim=dim,
                    dim_head=dim_head,
                    heads=heads,
                    dropout=attn_dropout,
                    rotary_embed=rotary_embed,
                    flash=flash_attn,
                    sage_attention=sage_attention
                )

            self.layers.append(ModuleList([
                attn,
                FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout)
            ]))

        self.norm = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x):

        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)


# bandsplit module

class BandSplit(Module):
    @beartype
    def __init__(
            self,
            dim,
            dim_inputs: Tuple[int, ...]
    ):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = ModuleList([])

        for dim_in in dim_inputs:
            net = nn.Sequential(
                RMSNorm(dim_in),
                nn.Linear(dim_in, dim)
            )

            self.to_features.append(net)

        self._fast_buckets = None
        self._fast_device = None
        self._fast_idx_cache = {}
        self._fast_unsupported = False

    def _prepare_fast(self, device):
        if self._fast_unsupported:
            return False
        if self._fast_buckets is not None and self._fast_device == device:
            return True
        try:
            dims = [int(d) for d in self.dim_inputs]
            n_bands = len(dims)
            if n_bands == 0 or n_bands > 128 or max(dims) > 520:
                self._fast_unsupported = True
                return False
            out_dims = []
            for net in self.to_features:
                if len(net) < 2 or not isinstance(net[1], nn.Linear) or not hasattr(net[0], 'gamma'):
                    self._fast_unsupported = True
                    return False
                out_dims.append(net[1].out_features)
            if len(set(out_dims)) != 1:
                self._fast_unsupported = True
                return False
            out_dim = out_dims[0]

            starts = []
            off = 0
            for d in dims:
                starts.append(off)
                off += d
            total = off

            caps = [32, 48, 64, 96, 128, 192, 256, 384, 520]
            bucket_defs = []
            prev = 0
            for cap in caps:
                idxs = [i for i, d in enumerate(dims) if prev < d <= cap]
                if idxs:
                    bucket_defs.append((idxs, cap))
                prev = cap

            buckets = []
            for idxs, cap in bucket_defs:
                ws = []
                gs = []
                bs = []
                ds = []
                for i in idxs:
                    norm = self.to_features[i][0]
                    lin = self.to_features[i][1]
                    d = dims[i]
                    wf = lin.weight.detach().to(device=device, dtype=torch.float16)
                    wp = torch.zeros(out_dim, cap, device=device, dtype=torch.float16)
                    wp[:, :d] = wf
                    ws.append(wp)
                    g = norm.gamma.detach().to(device=device, dtype=torch.float32)
                    gp = torch.ones(cap, device=device, dtype=torch.float32)
                    gp[:d] = g
                    gs.append(gp)
                    if lin.bias is None:
                        bs.append(torch.zeros(out_dim, device=device, dtype=torch.float16))
                    else:
                        bs.append(lin.bias.detach().to(device=device, dtype=torch.float16))
                    ds.append(d)
                # (Bg, out_dim, cap): k-contiguous weight rows let the batched GEMM
                # take the tensor-core HMMA path; _forward_fast passes the transpose view.
                W = torch.stack(ws, 0).contiguous()
                G = torch.stack(gs, 0)
                B_bias = torch.stack(bs, 0)
                D_t = torch.tensor(ds, device=device, dtype=torch.float32)
                out_idx = torch.tensor(idxs, device=device, dtype=torch.int64)
                buckets.append(dict(
                    idxs=idxs, cap=cap, Bg=len(idxs), W=W, G=G, D=D_t,
                    bias=B_bias, out_idx=out_idx,
                ))

            self._fast_dims = dims
            self._fast_starts = starts
            self._fast_total = total
            self._fast_out_dim = out_dim
            self._fast_nbands = n_bands
            self._fast_buckets = buckets
            self._fast_idx_cache = {}
            self._fast_device = device
            return True
        except Exception:
            self._fast_unsupported = True
            self._fast_buckets = None
            return False

    def _get_fast_indices(self, B, T, device):
        key = (B, T)
        cache = self._fast_idx_cache
        ent = cache.get(key)
        if ent is not None:
            return ent
        ntok = B * T
        total = self._fast_total
        pad = ntok * total
        tok = torch.arange(ntok, device=device, dtype=torch.int64)[:, None] * total
        arr = []
        for bd in self._fast_buckets:
            idxs, cap, bg = bd['idxs'], bd['cap'], bd['Bg']
            idx = torch.full((bg, ntok, cap), pad, dtype=torch.int64, device=device)
            local = torch.arange(cap, device=device, dtype=torch.int64)[None, :]
            for j, i in enumerate(idxs):
                d = self._fast_dims[i]
                idx[j, :, :d] = tok + self._fast_starts[i] + local[:, :d]
            arr.append(idx.reshape(-1))
        # 仅保留当前形状，避免尾块多形状时占用过多显存
        cache.clear()
        cache[key] = arr
        return arr

    def _forward_fast(self, x):
        B, T, total = x.shape
        ntok = B * T
        xflat = x.reshape(-1)
        xaug = torch.cat([xflat, xflat.new_zeros(1)])
        idxs = self._get_fast_indices(B, T, x.device)
        outs = []
        for bd, idx in zip(self._fast_buckets, idxs):
            bg, cap = bd['Bg'], bd['cap']
            xp = xaug.index_select(0, idx).view(bg, ntok, cap)
            sq = (xp * xp).sum(-1)
            inv = torch.rsqrt(sq / bd['D'][:, None] + 1e-12)
            xp = (xp * inv[..., None]) * bd['G'][:, None, :]
            y = torch.bmm(xp.half(), bd['W'].transpose(1, 2)) + bd['bias'][:, None, :]
            outs.append((bd['out_idx'], y))
        out = torch.empty(B, T, self._fast_nbands, self._fast_out_dim,
                          device=x.device, dtype=torch.float16)
        for oi, y in outs:
            out[:, :, oi, :] = y.view(-1, B, T, self._fast_out_dim).permute(1, 2, 0, 3)
        return out

    def forward(self, x):
        if (
            _nvk_fast_ops is not None
            and x.is_cuda
            and x.dtype == torch.float32
            and x.ndim == 3
            and not torch.is_grad_enabled()
            and torch.is_autocast_enabled()
            and _nvk_fast_ops.available()
            and self._prepare_fast(x.device)
        ):
            try:
                return self._forward_fast(x)
            except Exception:
                self._fast_unsupported = True
                self._fast_buckets = None

        x = x.split(self.dim_inputs, dim=-1)

        outs = []
        for split_input, to_feature in zip(x, self.to_features):
            split_output = to_feature(split_input)
            outs.append(split_output)

        return torch.stack(outs, dim=-2)


def MLP(
        dim_in,
        dim_out,
        dim_hidden=None,
        depth=1,
        activation=nn.Tanh
):
    dim_hidden = default(dim_hidden, dim_in)

    net = []
    dims = (dim_in, *((dim_hidden,) * depth), dim_out)

    for ind, (layer_dim_in, layer_dim_out) in enumerate(zip(dims[:-1], dims[1:])):
        is_last = ind == (len(dims) - 2)

        net.append(nn.Linear(layer_dim_in, layer_dim_out))

        if is_last:
            continue

        net.append(activation())

    return nn.Sequential(*net)


class MaskEstimator(Module):
    @beartype
    def __init__(
            self,
            dim,
            dim_inputs: Tuple[int, ...],
            depth,
            mlp_expansion_factor=4
    ):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_freqs = ModuleList([])
        dim_hidden = dim * mlp_expansion_factor

        for dim_in in dim_inputs:
            net = []

            mlp = nn.Sequential(
                MLP(dim, dim_in * 2, dim_hidden=dim_hidden, depth=depth),
                nn.GLU(dim=-1)
            )

            self.to_freqs.append(mlp)

    def forward(self, x):
        x = x.unbind(dim=-2)

        outs = []

        for band_features, mlp in zip(x, self.to_freqs):
            freq_out = mlp(band_features)
            outs.append(freq_out)

        return torch.cat(outs, dim=-1)


# main class

class MelBandRoformer(Module):

    @beartype
    def __init__(
            self,
            dim,
            *,
            depth,
            stereo=False,
            num_stems=1,
            time_transformer_depth=2,
            freq_transformer_depth=2,
            linear_transformer_depth=0,
            num_bands=60,
            dim_head=64,
            heads=8,
            attn_dropout=0.1,
            ff_dropout=0.1,
            flash_attn=True,
            dim_freqs_in=1025,
            sample_rate=44100,  # needed for mel filter bank from librosa
            stft_n_fft=2048,
            stft_hop_length=512,
            # 10ms at 44100Hz, from sections 4.1, 4.4 in the paper - @faroit recommends // 2 or // 4 for better reconstruction
            stft_win_length=2048,
            stft_normalized=False,
            stft_window_fn: Optional[Callable] = None,
            mask_estimator_depth=1,
            multi_stft_resolution_loss_weight=1.,
            multi_stft_resolutions_window_sizes: Tuple[int, ...] = (4096, 2048, 1024, 512, 256),
            multi_stft_hop_size=147,
            multi_stft_normalized=False,
            multi_stft_window_fn: Callable = torch.hann_window,
            match_input_audio_length=False,  # if True, pad output tensor to match length of input tensor
            mlp_expansion_factor=4,
            use_torch_checkpoint=False,
            skip_connection=False,
            sage_attention=False,
    ):
        super().__init__()

        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.use_torch_checkpoint = use_torch_checkpoint
        self.skip_connection = skip_connection

        self.layers = ModuleList([])

        if sage_attention:
            print("Use Sage Attention")

        transformer_kwargs = dict(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            attn_dropout=attn_dropout,
            ff_dropout=ff_dropout,
            flash_attn=flash_attn,
            sage_attention=sage_attention,
        )

        time_rotary_embed = RotaryEmbedding(dim=dim_head)
        freq_rotary_embed = RotaryEmbedding(dim=dim_head)

        for _ in range(depth):
            tran_modules = []
            if linear_transformer_depth > 0:
                tran_modules.append(Transformer(depth=linear_transformer_depth, linear_attn=True, **transformer_kwargs))
            tran_modules.append(
                Transformer(depth=time_transformer_depth, rotary_embed=time_rotary_embed, **transformer_kwargs)
            )
            tran_modules.append(
                Transformer(depth=freq_transformer_depth, rotary_embed=freq_rotary_embed, **transformer_kwargs)
            )
            self.layers.append(nn.ModuleList(tran_modules))

        self.stft_window_fn = partial(default(stft_window_fn, torch.hann_window), stft_win_length)

        self.stft_kwargs = dict(
            n_fft=stft_n_fft,
            hop_length=stft_hop_length,
            win_length=stft_win_length,
            normalized=stft_normalized
        )

        freqs = torch.stft(torch.randn(1, 4096), **self.stft_kwargs, window=torch.ones(stft_n_fft), return_complex=True).shape[1]

        # create mel filter bank
        # with librosa.filters.mel as in section 2 of paper

        mel_filter_bank_numpy = filters.mel(sr=sample_rate, n_fft=stft_n_fft, n_mels=num_bands)

        mel_filter_bank = torch.from_numpy(mel_filter_bank_numpy)

        # for some reason, it doesn't include the first freq? just force a value for now

        mel_filter_bank[0][0] = 1.

        # In some systems/envs we get 0.0 instead of ~1.9e-18 in the last position,
        # so let's force a positive value

        mel_filter_bank[-1, -1] = 1.

        # binary as in paper (then estimated masks are averaged for overlapping regions)

        freqs_per_band = mel_filter_bank > 0
        assert freqs_per_band.any(dim=0).all(), 'all frequencies need to be covered by all bands for now'

        repeated_freq_indices = repeat(torch.arange(freqs), 'f -> b f', b=num_bands)
        freq_indices = repeated_freq_indices[freqs_per_band]

        if stereo:
            freq_indices = repeat(freq_indices, 'f -> f s', s=2)
            freq_indices = freq_indices * 2 + torch.arange(2)
            freq_indices = rearrange(freq_indices, 'f s -> (f s)')

        self.register_buffer('freq_indices', freq_indices, persistent=False)
        self.register_buffer('freqs_per_band', freqs_per_band, persistent=False)

        num_freqs_per_band = reduce(freqs_per_band, 'b f -> b', 'sum')
        num_bands_per_freq = reduce(freqs_per_band, 'b f -> f', 'sum')

        self.register_buffer('num_freqs_per_band', num_freqs_per_band, persistent=False)
        self.register_buffer('num_bands_per_freq', num_bands_per_freq, persistent=False)

        # band split and mask estimator

        freqs_per_bands_with_complex = tuple(2 * f * self.audio_channels for f in num_freqs_per_band.tolist())

        self.band_split = BandSplit(
            dim=dim,
            dim_inputs=freqs_per_bands_with_complex
        )

        self.mask_estimators = nn.ModuleList([])

        for _ in range(num_stems):
            mask_estimator = MaskEstimator(
                dim=dim,
                dim_inputs=freqs_per_bands_with_complex,
                depth=mask_estimator_depth,
                mlp_expansion_factor=mlp_expansion_factor,
            )

            self.mask_estimators.append(mask_estimator)

        # for the multi-resolution stft loss

        self.multi_stft_resolution_loss_weight = multi_stft_resolution_loss_weight
        self.multi_stft_resolutions_window_sizes = multi_stft_resolutions_window_sizes
        self.multi_stft_n_fft = stft_n_fft
        self.multi_stft_window_fn = multi_stft_window_fn

        self.multi_stft_kwargs = dict(
            hop_length=multi_stft_hop_size,
            normalized=multi_stft_normalized
        )

        self.match_input_audio_length = match_input_audio_length

    def forward(
            self,
            raw_audio,
            target=None,
            return_loss_breakdown=False
    ):
        """
        einops

        b - batch
        f - freq
        t - time
        s - audio channel (1 for mono, 2 for stereo)
        n - number of 'stems'
        c - complex (2)
        d - feature dimension
        """

        device = raw_audio.device

        if raw_audio.ndim == 2:
            raw_audio = rearrange(raw_audio, 'b t -> b 1 t')

        batch, channels, raw_audio_length = raw_audio.shape

        istft_length = raw_audio_length if self.match_input_audio_length else None

        assert (not self.stereo and channels == 1) or (
                    self.stereo and channels == 2), 'stereo needs to be set to True if passing in audio signal that is stereo (channel dimension of 2). also need to be False if mono (channel dimension of 1)'

        # to stft

        raw_audio, batch_audio_channel_packed_shape = pack_one(raw_audio, '* t')

        stft_window = self.stft_window_fn(device=device)

        stft_repr = torch.stft(raw_audio, **self.stft_kwargs, window=stft_window, return_complex=True)
        stft_repr = torch.view_as_real(stft_repr)

        stft_repr = unpack_one(stft_repr, batch_audio_channel_packed_shape, '* f t c')

        # merge stereo / mono into the frequency, with frequency leading dimension, for band splitting
        stft_repr = rearrange(stft_repr,'b s f t c -> b (f s) t c')

        # index out all frequencies for all frequency ranges across bands ascending in one go

        batch_arange = torch.arange(batch, device=device)[..., None]

        # account for stereo

        x = stft_repr[batch_arange, self.freq_indices]

        # fold the complex (real and imag) into the frequencies dimension

        x = rearrange(x, 'b f t c -> b t (f c)')

        if self.use_torch_checkpoint:
            x = checkpoint(self.band_split, x, use_reentrant=False)
        else:
            x = self.band_split(x)

        # axial / hierarchical attention

        store = [None] * len(self.layers)
        for i, transformer_block in enumerate(self.layers):

            if len(transformer_block) == 3:
                linear_transformer, time_transformer, freq_transformer = transformer_block

                x, ft_ps = pack([x], 'b * d')
                if self.use_torch_checkpoint:
                    x = checkpoint(linear_transformer, x, use_reentrant=False)
                else:
                    x = linear_transformer(x)
                x, = unpack(x, ft_ps, 'b * d')
            else:
                time_transformer, freq_transformer = transformer_block

            if self.skip_connection:
                # Sum all previous
                for j in range(i):
                    x = x + store[j]

            _bb, _tt, _ff, _dd = x.shape
            x = x.permute(0, 2, 1, 3).reshape(_bb * _ff, _tt, _dd)

            if self.use_torch_checkpoint:
                x = checkpoint(time_transformer, x, use_reentrant=False)
            else:
                x = time_transformer(x)

            x = x.reshape(_bb, _ff, _tt, _dd).permute(0, 2, 1, 3).reshape(_bb * _tt, _ff, _dd)

            if self.use_torch_checkpoint:
                x = checkpoint(freq_transformer, x, use_reentrant=False)
            else:
                x = freq_transformer(x)

            x = x.view(_bb, _tt, _ff, _dd)

            if self.skip_connection:
                store[i] = x

        num_stems = len(self.mask_estimators)
        if self.use_torch_checkpoint:
            masks = torch.stack([checkpoint(fn, x, use_reentrant=False) for fn in self.mask_estimators], dim=1)
        else:
            masks = torch.stack([fn(x) for fn in self.mask_estimators], dim=1)
        masks = rearrange(masks, 'b n t (f c) -> b n f t c', c=2)

        # modulate frequency representation

        stft_repr = rearrange(stft_repr, 'b f t c -> b 1 f t c')

        # complex number multiplication

        stft_repr = torch.view_as_complex(stft_repr)
        masks = torch.view_as_complex(masks)

        masks = masks.type(stft_repr.dtype)

        # need to average the estimated mask for the overlapped frequencies

        scatter_indices = repeat(self.freq_indices, 'f -> b n f t', b=batch, n=num_stems, t=stft_repr.shape[-1])

        stft_repr_expanded_stems = repeat(stft_repr, 'b 1 ... -> b n ...', n=num_stems)
        masks_summed = torch.zeros_like(stft_repr_expanded_stems).scatter_add_(2, scatter_indices, masks)

        denom = repeat(self.num_bands_per_freq, 'f -> (f r) 1', r=channels)

        masks_averaged = masks_summed / denom.clamp(min=1e-8)

        # modulate stft repr with estimated mask

        stft_repr = stft_repr * masks_averaged

        # istft

        stft_repr = rearrange(stft_repr, 'b n (f s) t -> (b n s) f t', s=self.audio_channels)

        recon_audio = torch.istft(stft_repr, **self.stft_kwargs, window=stft_window, return_complex=False,
                                  length=istft_length)

        recon_audio = rearrange(recon_audio, '(b n s) t -> b n s t', b=batch, s=self.audio_channels, n=num_stems)

        if num_stems == 1:
            recon_audio = rearrange(recon_audio, 'b 1 s t -> b s t')

        # if a target is passed in, calculate loss for learning

        if not exists(target):
            return recon_audio

        if self.num_stems > 1:
            assert target.ndim == 4 and target.shape[1] == self.num_stems

        if target.ndim == 2:
            target = rearrange(target, '... t -> ... 1 t')

        target = target[..., :recon_audio.shape[-1]]  # protect against lost length on istft

        loss = F.l1_loss(recon_audio, target)

        multi_stft_resolution_loss = 0.

        for window_size in self.multi_stft_resolutions_window_sizes:
            res_stft_kwargs = dict(
                n_fft=max(window_size, self.multi_stft_n_fft),  # not sure what n_fft is across multi resolution stft
                win_length=window_size,
                return_complex=True,
                window=self.multi_stft_window_fn(window_size, device=device),
                **self.multi_stft_kwargs,
            )

            recon_Y = torch.stft(rearrange(recon_audio, '... s t -> (... s) t'), **res_stft_kwargs)
            target_Y = torch.stft(rearrange(target, '... s t -> (... s) t'), **res_stft_kwargs)

            multi_stft_resolution_loss = multi_stft_resolution_loss + F.l1_loss(recon_Y, target_Y)

        weighted_multi_resolution_loss = multi_stft_resolution_loss * self.multi_stft_resolution_loss_weight

        total_loss = loss + weighted_multi_resolution_loss

        if not return_loss_breakdown:
            return total_loss

        return total_loss, (loss, multi_stft_resolution_loss)