"""ContentVec / HuBERT eval model with the fairseq checkpoint layout.

只实现 SVC 编码器使用的前向路径，并直接按 checkpoint 的权重形状构造模块，
因此同一份实现可覆盖 ContentVec 256L9、768L12 以及同布局的 HuBERT large。
训练相关 head、mask embedding 和 label embedding 不参与推理。
"""

import re

import torch
import torch.nn as nn
import torch.nn.functional as F


CONV_KERNELS = (10, 3, 3, 3, 3, 2, 2)
CONV_STRIDES = (5, 2, 2, 2, 2, 2, 2)


class ConvFeatureExtraction(nn.Module):
    """fairseq conv_feature_layers: 第一层 GroupNorm，其余为普通卷积。"""

    def __init__(self, conv_dim=512):
        super().__init__()
        layers = []
        in_dim = 1
        for i, (kernel, stride) in enumerate(zip(CONV_KERNELS, CONV_STRIDES)):
            conv = nn.Conv1d(in_dim, conv_dim, kernel_size=kernel, stride=stride, bias=False)
            if i == 0:
                layers.append(nn.Sequential(
                    conv,
                    nn.Identity(),
                    nn.GroupNorm(conv_dim, conv_dim, affine=True),
                ))
            else:
                layers.append(nn.Sequential(conv))
            in_dim = conv_dim
        self.conv_layers = nn.ModuleList(layers)

    def forward(self, x):
        x = x.unsqueeze(1)
        for conv in self.conv_layers:
            x = F.gelu(conv(x))
        return x.transpose(1, 2)


def _norm_except_dim(v, dim):
    """torch.nn.utils.weight_norm 对指定维以外元素求 L2 norm。"""
    if v.dim() == 1:
        return v.norm()
    sizes = [1] * v.dim()
    sizes[dim] = v.size(dim)
    reduce_dims = [d for d in range(v.dim()) if d != dim]
    return v.norm(p=2, dim=reduce_dims, keepdim=True).expand(sizes).contiguous()


class SamePadConv1d(nn.Module):
    """fairseq SamePad 位置卷积的 weight_norm 参数布局。"""

    def __init__(self, embed_dim, kernel_size, groups):
        super().__init__()
        self.embed_dim = embed_dim
        self.kernel_size = kernel_size
        self.groups = groups
        self.bias = nn.Parameter(torch.zeros(embed_dim))
        self.weight_g = nn.Parameter(torch.ones(1, 1, kernel_size))
        in_per_group = embed_dim // groups
        self.weight_v = nn.Parameter(torch.zeros(embed_dim, in_per_group, kernel_size))

    def _weight(self):
        norm = _norm_except_dim(self.weight_v, 2)
        g = self.weight_g
        if g.shape != norm.shape:
            g = torch.ones_like(norm) * g
        return self.weight_v * (g / norm.clamp_min(1e-12))

    def forward(self, x):
        y = F.conv1d(
            x.transpose(1, 2),
            self._weight(),
            self.bias,
            padding=self.kernel_size // 2,
            groups=self.groups,
        )
        # 偶数 kernel 的 SamePad 从尾部去掉一个采样点，保持时间长度。
        y = y[:, :, :x.size(1)]
        return F.gelu(y).transpose(1, 2)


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
        bsz, length, _ = x.size()
        q = self.q_proj(x) * self.scaling
        k = self.k_proj(x)
        v = self.v_proj(x)

        def shape(t):
            return t.contiguous().view(
                bsz, length, self.num_heads, self.head_dim
            ).transpose(1, 2)

        q, k, v = shape(q), shape(k), shape(v)
        attn = torch.matmul(q, k.transpose(-1, -2))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, length, self.embed_dim)
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    """fairseq TransformerSentenceEncoderLayer，支持 pre/post LayerNorm。"""

    def __init__(self, embed_dim, ffn_dim, num_heads, layer_norm_first=False):
        super().__init__()
        self.layer_norm_first = layer_norm_first
        self.self_attn = MultiHeadAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        residual = x
        if self.layer_norm_first:
            x = self.self_attn_layer_norm(x)
            x = self.self_attn(x)
            x = residual + x

            residual = x
            x = self.final_layer_norm(x)
            x = F.gelu(self.fc1(x))
            x = self.fc2(x)
            return residual + x

        x = self.self_attn(x)
        x = residual + x
        x = self.self_attn_layer_norm(x)

        residual = x
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        x = residual + x
        return self.final_layer_norm(x)


def _cfg_get(cfg, path, default=None):
    cur = cfg
    for key in path:
        if cur is None:
            return default
        if isinstance(cur, dict):
            cur = cur.get(key)
        else:
            cur = getattr(cur, key, None)
    return default if cur is None else cur


class HubertModel(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        conv_dim=512,
        ffn_dim=3072,
        num_layers=12,
        num_heads=12,
        pos_conv_kernel=128,
        pos_conv_groups=16,
        layer_norm_first=False,
        final_proj_dim=None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.feature_extractor = ConvFeatureExtraction(conv_dim)
        self.layer_norm = nn.LayerNorm(conv_dim)
        self.post_extract_proj = nn.Linear(conv_dim, embed_dim)
        self.encoder = nn.Module()
        self.encoder.pos_conv = nn.Sequential(
            SamePadConv1d(embed_dim, pos_conv_kernel, pos_conv_groups)
        )
        self.encoder.layer_norm = nn.LayerNorm(embed_dim)
        self.encoder.layers = nn.ModuleList([
            EncoderLayer(embed_dim, ffn_dim, num_heads, layer_norm_first)
            for _ in range(num_layers)
        ])
        if final_proj_dim is not None:
            self.final_proj = nn.Linear(embed_dim, final_proj_dim)

    @classmethod
    def from_state_dict(cls, state_dict, cfg=None):
        def shape(key):
            value = state_dict.get(key)
            return tuple(value.shape) if value is not None else None

        first_conv_weight = shape("feature_extractor.conv_layers.0.0.weight")
        post_weight = shape("post_extract_proj.weight")
        fc1_weight = shape("encoder.layers.0.fc1.weight")
        pos_v = shape("encoder.pos_conv.0.weight_v")
        pos_g = shape("encoder.pos_conv.0.weight_g")

        if first_conv_weight is None or post_weight is None or fc1_weight is None:
            raise RuntimeError("不是受支持的 ContentVec/HuBERT checkpoint：缺少编码器权重")

        conv_dim = first_conv_weight[0]
        embed_dim = post_weight[0]
        ffn_dim = fc1_weight[0]
        num_layers = 0
        layer_re = re.compile(r"encoder\.layers\.(\d+)\.")
        for key in state_dict:
            match = layer_re.match(key)
            if match:
                num_layers = max(num_layers, int(match.group(1)) + 1)
        if num_layers == 0:
            raise RuntimeError("checkpoint 中没有 Transformer encoder layers")

        pos_kernel = pos_g[-1] if pos_g else 128
        pos_groups = embed_dim // pos_v[1] if pos_v else 16
        final_proj_dim = shape("final_proj.weight")
        final_proj_dim = final_proj_dim[0] if final_proj_dim else None
        num_heads = int(_cfg_get(
            cfg, ("model", "encoder_attention_heads"),
            _cfg_get(cfg, ("encoder_attention_heads",), 12),
        ))
        layer_norm_first = bool(_cfg_get(
            cfg, ("model", "layer_norm_first"),
            _cfg_get(cfg, ("layer_norm_first",), False),
        ))

        return cls(
            embed_dim=embed_dim,
            conv_dim=conv_dim,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            pos_conv_kernel=pos_kernel,
            pos_conv_groups=pos_groups,
            layer_norm_first=layer_norm_first,
            final_proj_dim=final_proj_dim,
        )

    def load_checkpoint_state(self, state_dict):
        state_dict = {
            key: value for key, value in state_dict.items()
            if not key.startswith(("mask_emb", "label_embs_concat"))
        }
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        # final_proj 只存在于部分 HuBERT/ContentVec 模型；from_state_dict 已按权重建模块。
        missing = [key for key in missing if not key.startswith("final_proj.")]
        if missing:
            raise RuntimeError(f"ContentVec/HuBERT 权重缺失: {missing}")
        return unexpected

    def forward_encoder(self, x, output_layer=None):
        x = self.feature_extractor(x)
        x = self.layer_norm(x)
        x = self.post_extract_proj(x)
        if output_layer == 0:
            return x

        x = x + self.encoder.pos_conv[0](x)
        x = self.encoder.layer_norm(x)
        for index, layer in enumerate(self.encoder.layers):
            x = layer(x)
            if output_layer is not None and index + 1 == output_layer:
                return x
        return x

    @torch.no_grad()
    def extract_features(self, source, padding_mask=None, output_layer=None, **kwargs):
        feats = self.forward_encoder(source, output_layer=output_layer)
        return feats, padding_mask
