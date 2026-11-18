"""SG-PANet (SGDNet): Structural-Guidance Panoptic & Segmentation Network."""

import io
import math
import os
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum
from timm.layers import DropPath, LayerNorm2d, trunc_normal_


def conv_norm_act(
    in_ch: int,
    out_ch: int,
    kernel_size: int = 1,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
    act: bool = True,
) -> nn.Sequential:
    """Build a Conv2d -> InstanceNorm2d -> LeakyReLU (or Identity) sequential block."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False),
        nn.InstanceNorm2d(out_ch, affine=True),
        nn.LeakyReLU(0.01, inplace=True) if act else nn.Identity(),
    )


def _init_mit_weights(m: nn.Module) -> None:
    """Initialize Linear, LayerNorm, and Conv2d layers following SegFormer MiT conventions."""
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        nn.init.normal_(m.weight, 0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class DWConv(nn.Module):
    """Depthwise 3x3 convolution operating on flattened (B, N, C) token sequences."""

    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=True)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, _, C = x.shape
        x = self.dwconv(x.transpose(1, 2).contiguous().view(B, C, H, W))
        return x.flatten(2).transpose(1, 2).contiguous()


class MixFFN(nn.Module):
    """SegFormer Mix-FFN block combining linear projections with a 3x3 depthwise conv."""

    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.drop(self.act(self.dwconv(self.fc1(x), H, W)))
        return self.drop(self.fc2(x))


class EfficientSelfAttention(nn.Module):
    """Spatial-reduction multi-head self-attention for hierarchical MiT stages."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        sr_ratio: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        h = self.num_heads
        q = self.q(x).reshape(B, N, h, self.head_dim).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_sr = self.sr(x.transpose(1, 2).reshape(B, C, H, W)).reshape(B, C, -1).transpose(1, 2)
            x_sr = self.norm(x_sr)
        else:
            x_sr = x

        k, v = self.kv(x_sr).reshape(B, -1, 2, h, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        attn = self.attn_drop(((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


class MiTBlock(nn.Module):
    """Transformer block pairing EfficientSelfAttention and MixFFN with DropPath."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int,
        sr_ratio: int,
        drop_path: float = 0.0,
        drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = EfficientSelfAttention(dim, num_heads, sr_ratio, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn = MixFFN(dim, hidden_features=dim * mlp_ratio, drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        return x + self.drop_path(self.ffn(self.norm2(x), H, W))


class OverlapPatchEmbed(nn.Module):
    """Overlapping strided convolution patch embedding with LayerNorm."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, stride: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=stride, padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor):
        x = self.proj(x)
        _, _, H, W = x.shape
        return self.norm(x.flatten(2).transpose(1, 2)), H, W


class MiTB0Encoder(nn.Module):
    """Four-stage Mix Transformer (MiT-B0) hierarchical backbone."""

    EMBED_DIMS = [32, 64, 160, 256]
    NUM_LAYERS = [2, 2, 2, 2]
    NUM_HEADS = [1, 2, 5, 8]
    SR_RATIOS = [2, 2, 2, 1]
    MLP_RATIOS = [4, 4, 4, 4]

    def __init__(self, in_channels: int = 3, drop_path_rate: float = 0.1):
        super().__init__()
        in_dims = [in_channels, *self.EMBED_DIMS[:-1]]
        patch_cfg = [(7, 4), (3, 2), (3, 2), (3, 2)]
        self.patch_embeds = nn.ModuleList([
            OverlapPatchEmbed(ic, oc, patch_size=ps, stride=st)
            for ic, oc, (ps, st) in zip(in_dims, self.EMBED_DIMS, patch_cfg)
        ])

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(self.NUM_LAYERS))]
        cur = 0
        self.stages = nn.ModuleList()
        for i, n_blk in enumerate(self.NUM_LAYERS):
            self.stages.append(nn.ModuleList([
                MiTBlock(
                    dim=self.EMBED_DIMS[i],
                    num_heads=self.NUM_HEADS[i],
                    mlp_ratio=self.MLP_RATIOS[i],
                    sr_ratio=self.SR_RATIOS[i],
                    drop_path=dpr[cur + j],
                )
                for j in range(n_blk)
            ]))
            cur += n_blk

        self.norms = nn.ModuleList([nn.LayerNorm(d) for d in self.EMBED_DIMS])
        self.apply(_init_mit_weights)

    def forward(self, x: torch.Tensor):
        feats = []
        for patch_embed, stage, norm in zip(self.patch_embeds, self.stages, self.norms):
            x, H, W = patch_embed(x)
            for blk in stage:
                x = blk(x, H, W)
            x_norm = norm(x)
            B, _, C = x_norm.shape
            feat = x_norm.transpose(1, 2).view(B, C, H, W)
            feats.append(feat)
            x = feat
        return feats


class HRStem(nn.Module):
    """High-resolution stem producing H/2 (128x128) fine-grained spatial features."""

    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            *conv_norm_act(in_channels, out_channels // 2, kernel_size=3, stride=1, padding=1),
            *conv_norm_act(out_channels // 2, out_channels, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class CompactMultiScaleContext(nn.Module):
    """Safe multi-scale bottleneck context block using dilation rates 1 and 2 with a residual shortcut."""

    def __init__(self, in_ch: int = 512, out_ch: int = 512):
        super().__init__()
        mid_ch = in_ch // 4
        self.b1 = conv_norm_act(in_ch, mid_ch, kernel_size=1)
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, dilation=1, groups=in_ch, bias=False),
            *conv_norm_act(in_ch, mid_ch, kernel_size=1),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=2, dilation=2, groups=in_ch, bias=False),
            *conv_norm_act(in_ch, mid_ch, kernel_size=1),
        )
        self.project = conv_norm_act(mid_ch * 3, out_ch, kernel_size=1)
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)) + self.shortcut(x)


class SGDC(nn.Module):
    """Structure-Guided Dynamic Convolution block conditioned on SGE boundary guidance."""

    def __init__(
        self,
        dim: int,
        guide_ch: int = 16,
        num_heads: int = 4,
        kernel_size: int = 7,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.0,
        ls_init: float = 1e-6,
    ):
        super().__init__()
        self.dim = dim
        self.h = num_heads
        self.k = kernel_size
        self.k_area = kernel_size * kernel_size

        self.proj_guidance = nn.Conv2d(guide_ch, dim, 1)
        self.attn = nn.Conv2d(dim, dim * 2 + self.h * self.k_area, 1)
        self.norm1 = LayerNorm2d(dim)
        self.norm2 = LayerNorm2d(dim)
        self.dwconv = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, dim, 1))
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()
        self.ls1 = nn.Parameter(ls_init * torch.ones(dim))
        self.ls2 = nn.Parameter(ls_init * torch.ones(dim))

    def forward(self, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        identity = x
        g = self.proj_guidance(F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False, antialias=True))
        attn1, attn2, kernel = torch.split(self.attn(x + g), [self.dim, self.dim, self.h * self.k_area], dim=1)

        attn1 = torch.sigmoid(attn1)
        attn2 = torch.softmax(attn2, dim=1)

        B, _, H, W = x.shape
        kernel = torch.softmax(kernel.view(B, self.h, self.k_area, H, W), dim=2)
        cols = F.unfold(F.pad(x, [self.k // 2] * 4, mode="reflect"), kernel_size=self.k, stride=1)
        cols = cols.view(B, self.h, self.dim // self.h, self.k_area, H, W)

        out = einsum(cols, kernel, "b h c k h_dim w_dim, b h k h_dim w_dim -> b h c h_dim w_dim")
        out = self.norm1(out.reshape(B, self.dim, H, W).contiguous() * attn1 * attn2)
        out = identity + self.drop_path(self.ls1.view(1, -1, 1, 1) * out)
        return out + self.drop_path(
            self.ls2.view(1, -1, 1, 1) * self.mlp(self.norm2(self.dwconv(out.contiguous())).contiguous())
        )


class EdgeEnhancer(nn.Module):
    """Enhance boundary responses by combining a 3x3 conv block with Sobel gradient magnitude."""

    def __init__(self, in_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False)
        self.norm = nn.InstanceNorm2d(in_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.act(self.norm(self.conv(x)))
        B, C, H, W = x.shape
        x_flat = x.view(B * C, 1, H, W)
        gx = F.conv2d(x_flat, self.sobel_x, padding=1)
        gy = F.conv2d(x_flat, self.sobel_y, padding=1)
        return res + torch.sqrt(gx ** 2 + gy ** 2 + 1e-6).view(B, C, H, W)


class BottleneckRefiner(nn.Module):
    """Residual depthwise-separable refinement block for structural guidance features."""

    def __init__(self, ch: int):
        super().__init__()
        self.net = nn.Sequential(
            *conv_norm_act(ch, ch, kernel_size=3, padding=1, groups=ch),
            *conv_norm_act(ch, ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SGE(nn.Module):
    """High-Resolution Structural Guidance Extractor predicting edge logits and guidance maps."""

    def __init__(self, s4_in: int = 512, s0_in: int = 64, mid: int = 64, guide_ch: int = 16, bottleneck: int = 64):
        super().__init__()
        self.conv_s4 = conv_norm_act(s4_in, mid, kernel_size=1)
        self.conv_s0 = conv_norm_act(s0_in, mid, kernel_size=1)
        self.enhance = EdgeEnhancer(mid)
        self.refiner = BottleneckRefiner(bottleneck)
        self.edge_head = nn.Conv2d(bottleneck, 1, 1)
        self.guidance_head = conv_norm_act(bottleneck, guide_ch, kernel_size=3, padding=1)
        self.out_guidance = self.guidance_head
        self.out_edge_map = self.edge_head

    def forward(self, s4: torch.Tensor, s0: torch.Tensor):
        f4 = F.interpolate(self.conv_s4(s4), size=s0.shape[2:], mode="bilinear", align_corners=False)
        f = self.refiner(self.enhance(f4 + self.conv_s0(s0)))
        return self.edge_head(f), self.guidance_head(f)


class DualPoolingSE(nn.Module):
    """Dual-Pooling Squeeze-and-Excitation combining average and max pooling channel attention."""

    def __init__(self, in_chs: int, se_ratio: float = 0.25, divisor: int = 4):
        super().__init__()
        reduced_chs = max(divisor, int(in_chs * se_ratio + divisor / 2) // divisor * divisor)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_chs, reduced_chs, 1, bias=False),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(reduced_chs, in_chs, 1, bias=False),
        )
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class GhostModule(nn.Module):
    """Ghost convolution module generating intrinsic and cheap depthwise feature maps."""

    def __init__(
        self,
        inp: int,
        oup: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        relu: bool = True,
    ):
        super().__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)
        self.primary_conv = conv_norm_act(
            inp, init_channels, kernel_size=kernel_size, stride=stride, padding=kernel_size // 2, act=relu
        )
        self.cheap_operation = conv_norm_act(
            init_channels, new_channels, kernel_size=dw_size, padding=dw_size // 2, groups=init_channels, act=relu
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        return torch.cat([x1, self.cheap_operation(x1)], dim=1)[:, : self.oup, :, :]


class SpatialGhostBottleneck(nn.Module):
    """Inverted Ghost bottleneck with spatial 3x3 depthwise conv, DP-SE, and residual shortcut."""

    def __init__(self, in_chs: int, mid_chs: int, out_chs: int, dw_kernel_size: int = 3, se_ratio: float = 0.25):
        super().__init__()
        self.ghost1 = GhostModule(in_chs, mid_chs, kernel_size=1, relu=True)
        self.conv_dw = nn.Conv2d(
            mid_chs, mid_chs, dw_kernel_size, stride=1, padding=(dw_kernel_size - 1) // 2, groups=mid_chs, bias=False
        )
        self.bn_dw = nn.InstanceNorm2d(mid_chs, affine=True)
        self.act_dw = nn.LeakyReLU(0.01, inplace=True)
        self.se = DualPoolingSE(mid_chs, se_ratio=se_ratio) if se_ratio > 0.0 else nn.Identity()
        self.ghost2 = GhostModule(mid_chs, out_chs, kernel_size=1, relu=False)
        self.shortcut = (
            nn.Identity()
            if in_chs == out_chs
            else nn.Sequential(nn.Conv2d(in_chs, out_chs, 1, bias=False), nn.InstanceNorm2d(out_chs, affine=True))
        )
        self.act_out = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.act_dw(self.bn_dw(self.conv_dw(self.ghost1(x))))
        x = self.ghost2(self.se(x))
        return self.act_out(x + residual)


class SpatialDecoderBlock(nn.Module):
    """High-resolution dual 3x3 convolution decoder block with DP-SE and residual shortcut."""

    def __init__(self, in_ch: int, out_ch: int, se_ratio: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.in1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.act1 = nn.LeakyReLU(0.01, inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.in2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.se = DualPoolingSE(out_ch, se_ratio=se_ratio) if se_ratio > 0.0 else nn.Identity()
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.InstanceNorm2d(out_ch, affine=True))
        )
        self.act_out = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.se(self.in2(self.conv2(self.act1(self.in1(self.conv1(x))))))
        return self.act_out(out + res)


class GhostDecoderBlock(nn.Module):
    """Lightweight decoder block wrapping SpatialGhostBottleneck with 2x channel expansion."""

    def __init__(self, in_ch: int, out_ch: int, se_ratio: float = 0.25):
        super().__init__()
        self.block = SpatialGhostBottleneck(
            in_chs=in_ch, mid_chs=out_ch * 2, out_chs=out_ch, dw_kernel_size=3, se_ratio=se_ratio
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ChannelAttention(nn.Module):
    """CBAM channel attention using parallel average and max spatial pooling."""

    def __init__(self, in_ch: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        mid_ch = max(in_ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, in_ch, 1, bias=False),
        )
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.sig(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    """CBAM spatial attention computed from channel-wise mean and max maps."""

    def __init__(self, kernel: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel, padding=kernel // 2, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sig(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module (sequential channel then spatial attention)."""

    def __init__(self, in_ch: int):
        super().__init__()
        self.ca = ChannelAttention(in_ch)
        self.sa = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sa(self.ca(x))


class AdaptiveBoundaryGate(nn.Module):
    """Zero-initialized residual boundary modulation gate conditioned on edge probabilities."""

    def __init__(self, in_ch: int = 64):
        super().__init__()
        self.gate_conv = nn.Sequential(
            *conv_norm_act(in_ch + 1, in_ch, kernel_size=3, padding=1),
            nn.Conv2d(in_ch, in_ch, 1, bias=False),
            nn.InstanceNorm2d(in_ch, affine=True),
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, feat: torch.Tensor, edge_logits: torch.Tensor) -> torch.Tensor:
        mod = self.gate_conv(torch.cat([feat, torch.sigmoid(edge_logits)], dim=1))
        return feat + self.alpha * mod


class RefinementHead(nn.Module):
    """Upsample fused decoder features to target resolution and predict segmentation logits."""

    def __init__(self, in_ch: int, num_classes: int = 1):
        super().__init__()
        self.refine = nn.Sequential(
            *conv_norm_act(in_ch, in_ch, kernel_size=3, padding=1),
            nn.Conv2d(in_ch, num_classes, 1),
        )

    def forward(self, x: torch.Tensor, target_hw) -> torch.Tensor:
        return self.refine(F.interpolate(x, size=target_hw, mode="bilinear", align_corners=False))


class SGDNet(nn.Module):
    """SG-PANet / SGDNet unified architecture with HR-Stem, MiT-B0, SGE, SGDC, and hybrid U-Net++ decoder."""

    def __init__(
        self,
        num_classes: int = 1,
        input_channels: int = 3,
        pretrained: bool = True,
        drop_path_rate: float = 0.1,
        deep_supervision: bool = False,
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.num_classes = num_classes
        f = [64, 64, 128, 256, 512]

        self.stem = HRStem(in_channels=input_channels, out_channels=f[0])
        self.encoder = MiTB0Encoder(in_channels=input_channels, drop_path_rate=drop_path_rate)
        if pretrained:
            load_mit_b0_weights(self.encoder)

        for idx, (in_c, out_c) in enumerate(zip(MiTB0Encoder.EMBED_DIMS, f[1:]), start=1):
            setattr(self, f"adapt{idx}", conv_norm_act(in_c, out_c, kernel_size=1))

        self.context = CompactMultiScaleContext(in_ch=f[4], out_ch=f[4])
        self.sge = SGE(s4_in=f[4], s0_in=f[0], mid=64, guide_ch=16, bottleneck=64)

        for idx, ch in enumerate(f):
            setattr(self, f"sgdc{idx}", SGDC(dim=ch, guide_ch=16))

        for idx in range(1, 5):
            setattr(self, f"r{idx}", nn.Conv2d(f[idx], f[idx - 1], 1))

        self.conv0_1 = SpatialDecoderBlock(f[0] * 2, f[0])
        self.conv1_1 = GhostDecoderBlock(f[1] * 2, f[1])
        self.conv2_1 = GhostDecoderBlock(f[2] * 2, f[2])
        self.conv3_1 = GhostDecoderBlock(f[3] * 2, f[3])

        self.conv0_2 = SpatialDecoderBlock(f[0] * 3, f[0])
        self.conv1_2 = GhostDecoderBlock(f[1] * 3, f[1])
        self.conv2_2 = GhostDecoderBlock(f[2] * 3, f[2])

        self.conv0_3 = SpatialDecoderBlock(f[0] * 4, f[0])
        self.conv1_3 = GhostDecoderBlock(f[1] * 4, f[1])

        self.conv0_4 = SpatialDecoderBlock(f[0] * 5, f[0])

        self.fuse_head = conv_norm_act(f[0] * 3, f[0], kernel_size=1)
        self.att = CBAM(f[0])
        self.boundary_gate = AdaptiveBoundaryGate(in_ch=f[0])
        self.refine = RefinementHead(in_ch=f[0], num_classes=num_classes)

        self.aux_head2 = nn.Sequential(nn.Conv2d(f[0], num_classes, 1))
        self.aux_head3 = nn.Sequential(nn.Conv2d(f[0], num_classes, 1))

    def _fuse(self, proj: nn.Module, up_src: torch.Tensor, *skips: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(proj(up_src), size=skips[0].shape[2:], mode="bilinear", align_corners=False)
        return torch.cat([*skips, up], dim=1)

    def forward(self, x: torch.Tensor):
        target_hw = x.shape[2:]
        x0_0 = self.stem(x)
        s1, s2, s3, s4 = self.encoder(x)

        x1_0 = self.adapt1(s1)
        x2_0 = self.adapt2(s2)
        x3_0 = self.adapt3(s3)
        x4_0 = self.context(self.adapt4(s4))

        edge_map_raw, guidance = self.sge(x4_0, x0_0)

        x0_ref = self.sgdc0(x0_0, guidance)
        x1_ref = self.sgdc1(x1_0, guidance)
        x2_ref = self.sgdc2(x2_0, guidance)
        x3_ref = self.sgdc3(x3_0, guidance)
        x4_ref = self.sgdc4(x4_0, guidance)

        x0_1 = self.conv0_1(self._fuse(self.r1, x1_ref, x0_ref))
        x1_1 = self.conv1_1(self._fuse(self.r2, x2_ref, x1_ref))
        x2_1 = self.conv2_1(self._fuse(self.r3, x3_ref, x2_ref))
        x3_1 = self.conv3_1(self._fuse(self.r4, x4_ref, x3_ref))

        x0_2 = self.conv0_2(self._fuse(self.r1, x1_1, x0_ref, x0_1))
        x1_2 = self.conv1_2(self._fuse(self.r2, x2_1, x1_ref, x1_1))
        x2_2 = self.conv2_2(self._fuse(self.r3, x3_1, x2_ref, x2_1))

        x0_3 = self.conv0_3(self._fuse(self.r1, x1_2, x0_ref, x0_1, x0_2))
        x1_3 = self.conv1_3(self._fuse(self.r2, x2_2, x1_ref, x1_1, x1_2))

        x0_4 = self.conv0_4(self._fuse(self.r1, x1_3, x0_ref, x0_1, x0_2, x0_3))

        x_att = self.att(self.fuse_head(torch.cat([x0_2, x0_3, x0_4], dim=1)))
        x_gated = self.boundary_gate(x_att, edge_map_raw)

        out = self.refine(x_gated, target_hw=target_hw)
        edge_map = F.interpolate(edge_map_raw, size=target_hw, mode="bilinear", align_corners=False, antialias=True)

        if self.training and self.deep_supervision:
            aux2 = F.interpolate(self.aux_head2(x0_2), size=target_hw, mode="bilinear", align_corners=False)
            aux3 = F.interpolate(self.aux_head3(x0_3), size=target_hw, mode="bilinear", align_corners=False)
            return (out, aux3, aux2), edge_map

        return out, edge_map

    @torch.no_grad()
    def forward_tta(self, x: torch.Tensor):
        """Run 4-view flip test-time augmentation and average segmentation and edge logits."""
        was_training = self.training
        self.eval()
        outs, edges = [], []
        for dims in (None, (-1,), (-2,), (-1, -2)):
            x_aug = torch.flip(x, dims=dims) if dims else x
            out, edge = self.forward(x_aug)
            if dims:
                out = torch.flip(out, dims=dims)
                edge = torch.flip(edge, dims=dims)
            outs.append(out)
            edges.append(edge)
        if was_training:
            self.train()
        return sum(outs[1:], outs[0]) / 4.0, sum(edges[1:], edges[0]) / 4.0


_HF_BLOCK_KEY_MAP = (
    ("norm1", "layer_norm_1"),
    ("attn.q", "attention.self.query"),
    ("attn.proj", "attention.output.dense"),
    ("norm2", "layer_norm_2"),
    ("ffn.fc1", "mlp.dense1"),
    ("ffn.dwconv.dwconv", "mlp.dwconv.dwconv"),
    ("ffn.fc2", "mlp.dense2"),
)


def load_mit_b0_weights(encoder: MiTB0Encoder, ckpt_path: str = None) -> None:
    """Load official ImageNet-1k MiT-B0 weights from local paths or HuggingFace."""
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    candidates = [
        ckpt_path,
        "mit_b0_imagenet.pth",
        os.path.join(script_dir, "mit_b0_imagenet.pth"),
        "/kaggle/working/mit_b0_imagenet.pth",
        *(f"/kaggle/input/models/haanma/{name}/other/default/1/mit_b0_imagenet.pth"
          for name in ("seg-pre", "seg2", "seg3", "seg4")),
    ]
    for path in candidates:
        if path and os.path.exists(path):
            try:
                encoder.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
                print(f"[SUCCESS] Loaded ImageNet Pretrained Weights from: {path}")
                return
            except Exception:
                pass

    try:
        print("[INFO] Downloading ImageNet Pretrained Weights from HuggingFace (nvidia/mit-b0)...")
        url = "https://huggingface.co/nvidia/mit-b0/resolve/main/pytorch_model.bin"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            hf_sd = torch.load(io.BytesIO(resp.read()), map_location="cpu")

        our_sd = {}
        for i, n_blks in enumerate(MiTB0Encoder.NUM_LAYERS):
            for suffix in ("weight", "bias"):
                our_sd[f"patch_embeds.{i}.proj.{suffix}"] = hf_sd[f"segformer.encoder.patch_embeddings.{i}.proj.{suffix}"]
                our_sd[f"patch_embeds.{i}.norm.{suffix}"] = hf_sd[f"segformer.encoder.patch_embeddings.{i}.layer_norm.{suffix}"]
                our_sd[f"norms.{i}.{suffix}"] = hf_sd[f"segformer.encoder.layer_norm.{i}.{suffix}"]

            for j in range(n_blks):
                pour, phf = f"stages.{i}.{j}", f"segformer.encoder.block.{i}.{j}"
                for our_key, hf_key in _HF_BLOCK_KEY_MAP:
                    for suffix in ("weight", "bias"):
                        our_sd[f"{pour}.{our_key}.{suffix}"] = hf_sd[f"{phf}.{hf_key}.{suffix}"]
                for suffix in ("weight", "bias"):
                    k_t = hf_sd[f"{phf}.attention.self.key.{suffix}"]
                    v_t = hf_sd[f"{phf}.attention.self.value.{suffix}"]
                    our_sd[f"{pour}.attn.kv.{suffix}"] = torch.cat([k_t, v_t], dim=0)

                if f"{phf}.attention.self.sr.weight" in hf_sd:
                    srw = hf_sd[f"{phf}.attention.self.sr.weight"]
                    if i in (0, 1):
                        srw = F.interpolate(srw, size=(2, 2), mode="bilinear", align_corners=False)
                    our_sd[f"{pour}.attn.sr.weight"] = srw
                    our_sd[f"{pour}.attn.sr.bias"] = hf_sd[f"{phf}.attention.self.sr.bias"]
                    our_sd[f"{pour}.attn.norm.weight"] = hf_sd[f"{phf}.attention.self.layer_norm.weight"]
                    our_sd[f"{pour}.attn.norm.bias"] = hf_sd[f"{phf}.attention.self.layer_norm.bias"]

        encoder.load_state_dict(our_sd, strict=True)
        print("[SUCCESS] Loaded ImageNet Pretrained Weights from HuggingFace!")
    except Exception as exc:
        print(f"[WARNING] Could not load ImageNet weights ({exc}), training from scratch.")


PANet = SGDNet
SegFormer8 = SGDNet
SegFormerUnified = SGDNet
