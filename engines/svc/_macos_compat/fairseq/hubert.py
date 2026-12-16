"""Minimal HuBERT (fairseq wav2vec2 layout) inference model.

Rebuilds the exact module tree of the fairseq checkpoint
`checkpoint_best_legacy_500.pt` (ContentVec 768-L12) so the state dict loads
1:1, without the `fairseq` package (cannot be built on Python 3.13 / numpy 2).

Only the eval path used by vencoder/ContentVec768L12 is implemented:
conv feature extractor -> layer_norm -> post_extract_proj -> pos_conv ->
encoder layer_norm -> 12 post-LN transformer layers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvFeatureExtraction(nn.Module):
    """fairseq conv_feature_layers: (512,10,5) + 4 x (512,3,2) + 2 x (512,2,2)."""

    def __init__(self, conv_dim=512,
                 kernels=(10, 3, 3, 3, 3, 2, 2),
                 strides=(5, 2, 2, 2, 2, 2, 2)):
        super().__init__()
        layers = []
        in_dim = 1
        for i, (k, s) in enumerate(zip(kernels, strides)):
            conv = nn.Conv1d(in_dim, conv_dim, kernel_size=k, stride=s, bias=False)
            if i == 0:
                # 权重复查：只有第一层带 GroupNorm(conv_dim, conv_dim)
                # （权重键名 .0.0 / .0.2，其余层只有 .0）
                layers.append(nn.Sequential(conv, nn.Identity(),
                                            nn.GroupNorm(conv_dim, conv_dim, affine=True)))
            else:
                layers.append(nn.Sequential(conv))
            in_dim = conv_dim
        self.conv_layers = nn.ModuleList(layers)

    def forward(self, x):
        x = x.unsqueeze(1)                # (B, 1, T)
        for conv in self.conv_layers:
            # fairseq block: conv -> (第一层 GroupNorm) -> GELU
            x = F.gelu(conv(x))           # (B, C, T')
        return x.transpose(1, 2)          # (B, T, C)


def _norm_except_dim(v, dim):
    """torch.nn.utils.weight_norm 里的同名逻辑：对除 dim 以外的所有维取 L2 范数。"""
    if v.dim() == 1:
        return v.norm()
    sizes = [1] * v.dim()
    sizes[dim] = v.size(dim)
    return v.norm(p=2, dim=[d for d in range(v.dim()) if d != dim], keepdim=True) \
        .expand(sizes).contiguous()


class SamePadConv1d(nn.Module):
    """fairseq Conv1d weight-norm parametrisation (weight_g / weight_v)."""

    def __init__(self, embed_dim, kernel_size=128, groups=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.kernel_size = kernel_size
        self.groups = groups
        self.bias = nn.Parameter(torch.zeros(embed_dim))
        # fairseq: nn.utils.weight_norm(conv, name="weight", dim=2)
        # 范数对除 kernel 维以外的所有维度取（即每个 (out, in) 一行一个范数），
        # 权重 = v * g / norm；g 在 onnx 余量里可能被压成 (1,1,k)，靠广播对齐。
        self.weight_g = nn.Parameter(torch.ones(1, 1, kernel_size))
        self.weight_v = nn.Parameter(torch.zeros(embed_dim, embed_dim // groups, kernel_size))

    def _weight(self):
        dim = 2
        norm = self.weight_v.norm_except_dim(dim) if hasattr(self.weight_v, "norm_except_dim") \
            else _norm_except_dim(self.weight_v, dim)
        g = self.weight_g
        if g.shape != norm.shape:
            g = torch.ones_like(norm) * g
        return self.weight_v * (g / norm.clamp_min(1e-12))

    def forward(self, x):
        y = F.conv1d(x.transpose(1, 2), self._weight(), self.bias,
                     padding=self.kernel_size // 2, groups=self.groups)
        # fairseq 的 SamePad(128)：偶数 kernel 从尾部去掉 1 个（等价于取前 T 个）
        y = y[:, :, :x.size(1)]
        y = F.gelu(y)
        return y.transpose(1, 2)


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        bsz, tgt_len, _ = x.size()
        q = self.q_proj(x) * self.scaling
        k = self.k_proj(x)
        v = self.v_proj(x)

        def shape(t):
            return t.contiguous().view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)

        q, k, v = shape(q), shape(k), shape(v)
        attn = torch.matmul(q, k.transpose(-1, -2))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, tgt_len, self.embed_dim)
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    """fairseq TransformerSentenceEncoderLayer, layer_norm_first=False."""

    def __init__(self, embed_dim=768, ffn_dim=3072, num_heads=12):
        super().__init__()
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        residual = x
        x = self.self_attn(x)
        x = residual + x
        x = self.self_attn_layer_norm(x)

        residual = x
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        x = residual + x
        x = self.final_layer_norm(x)
        return x


class HubertModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extractor = ConvFeatureExtraction()
        self.layer_norm = nn.LayerNorm(512)
        self.post_extract_proj = nn.Linear(512, 768)
        self.encoder = nn.Module()
        self.encoder.pos_conv = nn.Sequential(SamePadConv1d(768, 128, 16))
        self.encoder.layer_norm = nn.LayerNorm(768)
        self.encoder.layers = nn.ModuleList([EncoderLayer() for _ in range(12)])
        self.final_proj = nn.Linear(768, 256)

    def load_checkpoint_state(self, state_dict):
        state_dict = {k: v for k, v in state_dict.items()
                      if not k.startswith(("mask_emb", "label_embs_concat"))}
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        if missing:
            raise RuntimeError(f"ContentVec 权重缺失: {missing}")
        return unexpected

    def forward_encoder(self, x):
        x = self.feature_extractor(x)
        x = self.layer_norm(x)
        x = self.post_extract_proj(x)
        # fairseq TransformerEncoder.extract_features: x = x + pos_conv(x)
        x = x + self.encoder.pos_conv[0](x)
        x = self.encoder.layer_norm(x)
        for layer in self.encoder.layers:
            x = layer(x)
        return x

    @torch.no_grad()
    def extract_features(self, source, padding_mask=None, output_layer=12, **kwargs):
        feats = self.forward_encoder(source)
        return feats, padding_mask