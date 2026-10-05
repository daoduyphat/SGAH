"""
seg_former_9.py
===================================================================================
MÔ HÌNH CẢI TIẾN 9 (DEEPLY-SUPERVISED UNIFIED SOTA ARCHITECTURE)
Kế thừa toàn diện Bản 8 (MiT-B0, DP-SE, Asymmetric Ghost Decoder, 9.42M params)
và bổ sung Giám sát sâu đa tầng (Multi-Level Deep Supervision x0_1, x0_2, x0_3)
kết hợp Boundary-Weighted Structure IoU Loss.
Thiết kế tối ưu đồng thời trên cả 3 bộ dữ liệu:
  1. CoNIC 2022 (Tế bào mô bệnh học vi mô dày đặc, tối ưu Dice & Panoptic Quality PQ)
  2. ISIC 2016 -> PH2 (Cross-dataset generalization, kháng domain shift và nhiễu viền vignette)
  3. ISIC 2018 (5-fold cross-validation trên tổn thương da liễu)

CÁC CẢI TIẾN CỐT LÕI:
  1. Dual-Pooling Squeeze-and-Excitation (DP-SE):
     Kết hợp song song AdaptiveAvgPool2d (bắt ngữ cảnh toàn cục, lọc nhiễu vignette cho ISIC)
     và AdaptiveMaxPool2d (bảo toàn tín hiệu cực trị của các nhân tế bào tí hon <0.1% diện tích
     cho CoNIC, chống hiện tượng "mù vật thể nhỏ").
  2. Spatial Ghost Bottleneck (Levels 1..3):
     Inverted Bottleneck 2x expansion + DWConv 3x3 không gian thực thụ ở giữa (ngay cả khi stride=1)
     + DP-SE + Ghost projection. Giảm ~70% tham số các tầng sâu, chống overfitting hiệu quả.
  3. High-Resolution Spatial Decoder (Level 0 - 128x128):
     Duy trì hai lớp Conv 3x3 chuẩn kết hợp DP-SE và Residual shortcut tại 4 node giải mã cao nhất
     (x0_1, x0_2, x0_3, x0_4). Đảm bảo 100% inductive bias không gian để phân tách ranh giới tế bào 1-2 pixel.
  4. Adaptive Residual Boundary Gate:
     Thay thế phép nhân thô feat * (1 + gate) bằng phép cộng dư có học (alpha=0 khởi tạo),
     loại bỏ nguy cơ hàn dính 2 tế bào liền kề thành 1 cá thể, bảo vệ thuật toán Watershed.
  5. Compact Multi-Scale Context:
     Thay thế ASPP dilation lớn bằng nhánh đa tỷ lệ an toàn (dilation 1, 2) trên lưới 8x8
     kết hợp residual shortcut, không gây méo cấu trúc vi mô.
===================================================================================
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum
try:
    from timm.layers import DropPath, trunc_normal_
except ImportError:
    from timm.models.layers import DropPath, trunc_normal_


# ==============================================================
# PHẦN 1: MiT-B0 ENCODER (SegFormer NeurIPS 2021)
# ==============================================================

class DWConv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=True)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        x = x.transpose(1, 2).contiguous().view(B, C, H, W)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2).contiguous()


class MixFFN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.):
        super().__init__()
        self.fc1    = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act    = nn.GELU()
        self.fc2    = nn.Linear(hidden_features, in_features)
        self.drop   = nn.Dropout(drop)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
                nn.init.normal_(m.weight, 0, math.sqrt(2.0 / fan_out))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class EfficientSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int,
                 qkv_bias: bool = True, attn_drop: float = 0., proj_drop: float = 0.,
                 drop: float = 0.):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.scale     = self.head_dim ** -0.5

        self.q    = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv   = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr   = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=.02)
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

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        h = self.num_heads
        q = self.q(x).reshape(B, N, h, self.head_dim).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_sr = x.transpose(1, 2).reshape(B, C, H, W)
            x_sr = self.sr(x_sr).reshape(B, C, -1).transpose(1, 2)
            x_sr = self.norm(x_sr)
        else:
            x_sr = x

        kv = self.kv(x_sr).reshape(B, -1, 2, h, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out))


class MiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int,
                 sr_ratio: int, drop_path: float = 0., drop: float = 0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn  = EfficientSelfAttention(dim, num_heads, sr_ratio, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.ffn   = MixFFN(dim, hidden_features=dim * mlp_ratio, drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), H, W))
        x = x + self.drop_path(self.ffn(self.norm2(x), H, W))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, stride: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim,
                               kernel_size=patch_size,
                               stride=stride,
                               padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()

    def _init_weights(self):
        fan_out = (self.proj.kernel_size[0] * self.proj.kernel_size[1]
                   * self.proj.out_channels)
        nn.init.normal_(self.proj.weight, 0, math.sqrt(2.0 / fan_out))
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


class MiTB0Encoder(nn.Module):
    EMBED_DIMS  = [32, 64, 160, 256]
    NUM_LAYERS  = [2,  2,  2,   2  ]
    NUM_HEADS   = [1,  2,  5,   8  ]
    SR_RATIOS   = [2,  2,  2,   1  ]
    MLP_RATIOS  = [4,  4,  4,   4  ]

    def __init__(self, in_channels: int = 3, drop_path_rate: float = 0.1):
        super().__init__()
        self.patch_embeds = nn.ModuleList([
            OverlapPatchEmbed(in_channels,       self.EMBED_DIMS[0], patch_size=7, stride=4),
            OverlapPatchEmbed(self.EMBED_DIMS[0], self.EMBED_DIMS[1], patch_size=3, stride=2),
            OverlapPatchEmbed(self.EMBED_DIMS[1], self.EMBED_DIMS[2], patch_size=3, stride=2),
            OverlapPatchEmbed(self.EMBED_DIMS[2], self.EMBED_DIMS[3], patch_size=3, stride=2),
        ])

        total_blocks = sum(self.NUM_LAYERS)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_blocks)]
        cur = 0

        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.ModuleList([
                MiTBlock(
                    dim=self.EMBED_DIMS[i],
                    num_heads=self.NUM_HEADS[i],
                    mlp_ratio=self.MLP_RATIOS[i],
                    sr_ratio=self.SR_RATIOS[i],
                    drop_path=dpr[cur + j]
                )
                for j in range(self.NUM_LAYERS[i])
            ])
            cur += self.NUM_LAYERS[i]
            self.stages.append(stage)

        self.norms = nn.ModuleList([
            nn.LayerNorm(self.EMBED_DIMS[i]) for i in range(4)
        ])

    def forward(self, x: torch.Tensor):
        feats = []
        for i in range(4):
            x, H, W = self.patch_embeds[i](x)
            for blk in self.stages[i]:
                x = blk(x, H, W)
            x_norm = self.norms[i](x)
            B, N, C = x_norm.shape
            feat = x_norm.transpose(1, 2).view(B, C, H, W)
            feats.append(feat)
            x = feat
        return feats


# ==============================================================
# PHẦN 2: STEM & COMPACT MULTI-SCALE BOTTLENECK
# ==============================================================

class HRStem(nn.Module):
    """
    High-Resolution Stem tạo ra x0_0 độ phân giải thực 128x128 (H/2), 64 kênh.
    Bảo toàn toàn bộ khe hở và chi tiết tế bào/ranh giới vi mô.
    """
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels // 2, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(out_channels // 2, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class CompactMultiScaleContext(nn.Module):
    """
    Compact Multi-Scale Context Block tại đáy mạng x4 (8x8).
    Sử dụng các tỷ lệ giãn an toàn dilation=[1, 2] phù hợp kích thước 8x8
    (tránh hiện tượng grid artifact do dilation=4 gây ra trên ma trận nhỏ),
    kết hợp đường truyền tắt Residual để bảo toàn ngữ nghĩa sâu.
    """
    def __init__(self, in_ch: int = 512, out_ch: int = 512):
        super().__init__()
        mid_ch = in_ch // 4  # 128 channels per branch
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.InstanceNorm2d(mid_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, dilation=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.InstanceNorm2d(mid_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=2, dilation=2, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, mid_ch, 1, bias=False),
            nn.InstanceNorm2d(mid_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.project = nn.Sequential(
            nn.Conv2d(mid_ch * 3, out_ch, 1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.project(torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1))
        return out + res


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, dim):
        super().__init__(dim, eps=1e-6)

    def forward(self, x):
        x = rearrange(x, 'b c h w -> b h w c')
        x = super().forward(x)
        return rearrange(x, 'b h w c -> b c h w').contiguous()


# ==============================================================
# PHẦN 3: SGDC (Structurally-Guided Dynamic Convolution)
# ==============================================================

class SGDC(nn.Module):
    """
    Structure-Guided Dynamic Convolution (SGDC).
    Nhận đặc trưng từ encoder và bản đồ guidance từ SGE để căn chỉnh biên.
    """
    def __init__(self, dim, guide_ch=16, num_heads=4, kernel_size=7,
                 mlp_ratio=4., drop_path=0., ls_init=1e-6):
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
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )

        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()
        self.ls1 = nn.Parameter(ls_init * torch.ones(dim))
        self.ls2 = nn.Parameter(ls_init * torch.ones(dim))

    def forward(self, x, g):
        identity = x
        g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False, antialias=True)
        g = self.proj_guidance(g)
        w = self.attn(x + g)

        attn1, attn2, kernel = torch.split(w, [self.dim, self.dim, self.h * self.k_area], dim=1)

        attn1 = torch.sigmoid(attn1)
        attn2 = torch.softmax(attn2, dim=1)

        B, _, H, W = x.shape
        kernel = kernel.view(B, self.h, self.k_area, H, W)
        kernel = torch.softmax(kernel, dim=2)

        x_padded = F.pad(x, [self.k // 2] * 4, mode='reflect')
        cols = F.unfold(x_padded, kernel_size=self.k, stride=1)
        cols = cols.view(B, self.h, self.dim // self.h, self.k_area, H, W)

        out = einsum(cols, kernel, 'b h c k h_dim w_dim, b h k h_dim w_dim -> b h c h_dim w_dim')
        out = out.reshape(B, self.dim, H, W).contiguous()

        out = out * attn1 * attn2
        out = self.norm1(out)
        out = identity + self.drop_path(self.ls1.view(1, -1, 1, 1) * out)

        out = out + self.drop_path(self.ls2.view(1, -1, 1, 1) * self.mlp(self.norm2(self.dwconv(out.contiguous())).contiguous()))
        return out


# ==============================================================
# PHẦN 4: HIGH-RESOLUTION SGE (Structural Guidance Extractor)
# ==============================================================

class EdgeEnhancer(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False)
        self.norm = nn.InstanceNorm2d(in_ch, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)

        sobel_x = torch.tensor([[-1., 0., 1.],
                                [-2., 0., 2.],
                                [-1., 0., 1.]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.],
                                [ 0.,  0.,  0.],
                                [ 1.,  2.,  1.]]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, x):
        res = self.act(self.norm(self.conv(x)))
        B, C, H, W = x.shape
        x_flat = x.view(B * C, 1, H, W)
        gx = F.conv2d(x_flat, self.sobel_x, padding=1)
        gy = F.conv2d(x_flat, self.sobel_y, padding=1)
        grad = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6).view(B, C, H, W)
        return res + grad


class BottleneckRefiner(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.InstanceNorm2d(ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.InstanceNorm2d(ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x):
        return x + self.net(x)


class SGE(nn.Module):
    """
    High-Resolution Structural Guidance Extractor (HR-SGE).
    Trích xuất đặc trưng biên và bản đồ guidance ở độ phân giải 128x128.
    """
    def __init__(self, s4_in=512, s0_in=64, mid=64, guide_ch=16, bottleneck=64):
        super().__init__()
        self.conv_s4 = nn.Sequential(
            nn.Conv2d(s4_in, mid, 1, bias=False),
            nn.InstanceNorm2d(mid, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.conv_s0 = nn.Sequential(
            nn.Conv2d(s0_in, mid, 1, bias=False),
            nn.InstanceNorm2d(mid, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.enhance = EdgeEnhancer(mid)
        self.refiner = BottleneckRefiner(bottleneck)

        self.edge_head = nn.Conv2d(bottleneck, 1, 1)
        self.guidance_head = nn.Sequential(
            nn.Conv2d(bottleneck, guide_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(guide_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
        # Tương thích với hook trực quan hóa trong train_fix.py / train_fix_2.py
        self.out_guidance = self.guidance_head
        self.out_edge_map = self.edge_head

    def forward(self, s4, s0):
        H0, W0 = s0.shape[2], s0.shape[3]
        f4 = F.interpolate(self.conv_s4(s4), size=(H0, W0), mode='bilinear', align_corners=False)
        f0 = self.conv_s0(s0)
        f = self.enhance(f4 + f0)
        f = self.refiner(f)
        edge_map = self.edge_head(f)
        guidance = self.guidance_head(f)
        return edge_map, guidance


# ==============================================================
# PHẦN 5: DUAL-POOLING SE & GHOST MODULES
# ==============================================================

class DualPoolingSE(nn.Module):
    """
    Dual-Pooling Squeeze-and-Excitation (DP-SE).
    Giải quyết triệt để sự mâu thuẫn giữa ISIC (Macro) và CoNIC (Micro):
      - AdaptiveAvgPool2d(1): Tổng hợp bối cảnh toàn ảnh, triệt tiêu nhiễu nền vignette và lông tóc (cho ISIC).
      - AdaptiveMaxPool2d(1): Bảo toàn tín hiệu cực trị của các nhân tế bào tí hon (<0.1% diện tích),
        không để các tế bào nhỏ bị trung bình hóa hòa tan vào nền chất đệm (cho CoNIC).
    """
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
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return x * self.gate(avg_out + max_out)


class GhostModule(nn.Module):
    """Ghost Module (Han et al., CVPR 2020) thích nghi với InstanceNorm + LeakyReLU."""
    def __init__(self, inp: int, oup: int, kernel_size: int = 1, ratio: int = 2,
                 dw_size: int = 3, stride: int = 1, relu: bool = True):
        super().__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels * (ratio - 1)
        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
            nn.InstanceNorm2d(init_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True) if relu else nn.Identity(),
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2,
                      groups=init_channels, bias=False),
            nn.InstanceNorm2d(new_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True) if relu else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1, x2], dim=1)
        return out[:, :self.oup, :, :]


class SpatialGhostBottleneck(nn.Module):
    """
    Spatial Ghost Bottleneck cho các tầng giải mã sâu (Levels 1..3).
    Khắc phục triệt để lỗi thiếu tích chập không gian:
      1. Ghost expansion (2x mid_chs)
      2. DWConv 3x3 không gian thực thụ (luôn hoạt động ngay cả khi stride=1)
      3. Dual-Pooling SE (Avg + Max pool attention)
      4. Ghost projection (về out_chs)
      5. Residual shortcut connection
    """
    def __init__(self, in_chs: int, mid_chs: int, out_chs: int, dw_kernel_size: int = 3, se_ratio: float = 0.25):
        super().__init__()
        self.ghost1 = GhostModule(in_chs, mid_chs, kernel_size=1, relu=True)
        self.conv_dw = nn.Conv2d(
            mid_chs, mid_chs, dw_kernel_size, stride=1,
            padding=(dw_kernel_size - 1) // 2, groups=mid_chs, bias=False
        )
        self.bn_dw = nn.InstanceNorm2d(mid_chs, affine=True)
        self.act_dw = nn.LeakyReLU(0.01, inplace=True)
        self.se = DualPoolingSE(mid_chs, se_ratio=se_ratio) if se_ratio > 0. else nn.Identity()
        self.ghost2 = GhostModule(mid_chs, out_chs, kernel_size=1, relu=False)

        if in_chs == out_chs:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_chs, out_chs, 1, bias=False),
                nn.InstanceNorm2d(out_chs, affine=True)
            )
        self.act_out = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        x = self.ghost1(x)
        x = self.act_dw(self.bn_dw(self.conv_dw(x)))
        x = self.se(x)
        x = self.ghost2(x)
        return self.act_out(x + residual)


# ==============================================================
# PHẦN 6: ASYMMETRIC HYBRID DECODER BLOCKS
# ==============================================================

class SpatialDecoderBlock(nn.Module):
    """
    High-Resolution Spatial Decoder Block cho Level 0 (128x128).
    Sử dụng hai lớp Conv 3x3 chuẩn kết hợp Dual-Pooling SE và Residual shortcut.
    Cung cấp dung lượng biểu diễn không gian 2D tối đa để phân tách ranh giới tế bào 1-2 pixel
    trên CoNIC, đồng thời giữ khả năng lọc nhiễu cho ISIC.
    """
    def __init__(self, in_ch: int, out_ch: int, se_ratio: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.in1   = nn.InstanceNorm2d(out_ch, affine=True)
        self.act1  = nn.LeakyReLU(0.01, inplace=True)

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.in2   = nn.InstanceNorm2d(out_ch, affine=True)

        self.se = DualPoolingSE(out_ch, se_ratio=se_ratio) if se_ratio > 0. else nn.Identity()

        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.InstanceNorm2d(out_ch, affine=True)
            )
        else:
            self.shortcut = nn.Identity()
        self.act_out = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.shortcut(x)
        out = self.act1(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        out = self.se(out)
        return self.act_out(out + res)


class GhostDecoderBlock(nn.Module):
    """
    Lightweight Ghost Decoder Block cho các tầng sâu (Levels 1..3).
    Inverted Bottleneck 2x expansion + Spatial DWConv 3x3 + DP-SE + Ghost projection.
    Giảm ~70% tham số ở các tầng nhiều kênh, chống overfit mạnh mẽ trên tập da liễu ISIC.
    """
    def __init__(self, in_ch: int, out_ch: int, se_ratio: float = 0.25):
        super().__init__()
        mid_ch = out_ch * 2
        self.block = SpatialGhostBottleneck(
            in_chs=in_ch, mid_chs=mid_ch, out_chs=out_ch,
            dw_kernel_size=3, se_ratio=se_ratio
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ==============================================================
# PHẦN 7: ATTENTION & REFINEMENT HEADS
# ==============================================================

class ChannelAttention(nn.Module):
    def __init__(self, in_ch, reduction=16):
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

    def forward(self, x):
        return x * self.sig(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel, padding=kernel // 2, bias=False)
        self.sig  = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return x * self.sig(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.ca = ChannelAttention(in_ch)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


class AdaptiveBoundaryGate(nn.Module):
    """
    Adaptive Residual Boundary Gate:
    Thay vì nhân thô feat * (1.0 + gate) làm méo mó màng tế bào và gây dính chùm trên CoNIC,
    module học cơ chế điều biến thặng dư mềm:
        out = feat + alpha * gate([feat, edge_prob])
    trong đó alpha là tham số có thể học được khởi tạo bằng 0.
    - Tại thời điểm bắt đầu huấn luyện: alpha=0 giữ nguyên 100% đặc trưng nguyên bản (an toàn tuyệt đối như v4).
    - Quá trình huấn luyện: mạng tự động cân chỉnh lượng thông tin biên cần bổ sung mà không làm vỡ cụm cá thể.
    """
    def __init__(self, in_ch: int = 64):
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(in_ch + 1, in_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(in_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(in_ch, in_ch, 1, bias=False),
            nn.InstanceNorm2d(in_ch, affine=True),
        )
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, feat: torch.Tensor, edge_logits: torch.Tensor) -> torch.Tensor:
        edge_prob = torch.sigmoid(edge_logits)
        mod = self.gate_conv(torch.cat([feat, edge_prob], dim=1))
        return feat + self.alpha * mod


class RefinementHead(nn.Module):
    """Khôi phục chi tiết biên từ 128x128 lên 256x256 bằng Conv3x3 + IN + LeakyReLU."""
    def __init__(self, in_ch, num_classes=1):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(in_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(in_ch, num_classes, 1)
        )

    def forward(self, x, target_hw):
        x = F.interpolate(x, size=target_hw, mode='bilinear', align_corners=False)
        return self.refine(x)


# ==============================================================
# PHẦN 8: KIẾN TRÚC TỔNG THỂ SGDNet (Unified SOTA - v8)
# ==============================================================

class SGDNet(nn.Module):
    """
    SGD-Net v9 (Unified Architecture):
      - Backbone: High-Resolution Stem (128x128) + MiT-B0 Encoder (ImageNet pretrained)
      - Bottleneck: Compact Multi-Scale Context (dilation 1, 2 an toàn)
      - Guidance: High-Resolution SGE (EdgeEnhancer + Sobel) + SGDC trên cả 5 bậc phân giải
      - Decoder: Asymmetric Resolution-Aware Hybrid U-Net++:
          * Level 0 (128x128): SpatialDecoderBlock (Dual Conv 3x3 + DP-SE) bảo toàn ranh giới tế bào vi mô
          * Levels 1..3 (64->16): GhostDecoderBlock (Inverted Bottleneck + DWConv 3x3 + DP-SE) nén kênh & khử nhiễu
      - Fusion & Output: MFA Head + CBAM + AdaptiveBoundaryGate + RefinementHead
    """
    def __init__(self, num_classes=1, input_channels=3, pretrained=True,
                 drop_path_rate=0.1, deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.num_classes = num_classes

        f = [64, 64, 128, 256, 512]

        # 1. High-Resolution Stem: Độ phân giải thực 128x128 (H/2), 64 channels
        self.stem = HRStem(in_channels=input_channels, out_channels=f[0])

        # 2. MiT-B0 Encoder (Pretrained ImageNet-1k)
        self.encoder = MiTB0Encoder(
            in_channels=input_channels,
            drop_path_rate=drop_path_rate
        )
        if pretrained:
            load_mit_b0_weights(self.encoder)

        # 3. Adapter layers: Chiếu các stage của MiT-B0 về số kênh f
        mit_dims = MiTB0Encoder.EMBED_DIMS  # [32, 64, 160, 256]
        self.adapt1 = nn.Sequential(
            nn.Conv2d(mit_dims[0], f[1], 1, bias=False),
            nn.InstanceNorm2d(f[1], affine=True), nn.LeakyReLU(0.01, inplace=True)
        )
        self.adapt2 = nn.Sequential(
            nn.Conv2d(mit_dims[1], f[2], 1, bias=False),
            nn.InstanceNorm2d(f[2], affine=True), nn.LeakyReLU(0.01, inplace=True)
        )
        self.adapt3 = nn.Sequential(
            nn.Conv2d(mit_dims[2], f[3], 1, bias=False),
            nn.InstanceNorm2d(f[3], affine=True), nn.LeakyReLU(0.01, inplace=True)
        )
        self.adapt4 = nn.Sequential(
            nn.Conv2d(mit_dims[3], f[4], 1, bias=False),
            nn.InstanceNorm2d(f[4], affine=True), nn.LeakyReLU(0.01, inplace=True)
        )

        # 4. Compact Multi-Scale Context tại đáy mạng x4_0
        self.context = CompactMultiScaleContext(in_ch=f[4], out_ch=f[4])

        # 5. High-Resolution SGE: Trích xuất biên siêu sắc nét ở 128x128
        self.sge = SGE(s4_in=f[4], s0_in=f[0], mid=64, guide_ch=16, bottleneck=64)

        # 6. SGDC: Điều hướng biên trên toàn bộ 5 bậc phân giải
        self.sgdc0 = SGDC(dim=f[0], guide_ch=16)
        self.sgdc1 = SGDC(dim=f[1], guide_ch=16)
        self.sgdc2 = SGDC(dim=f[2], guide_ch=16)
        self.sgdc3 = SGDC(dim=f[3], guide_ch=16)
        self.sgdc4 = SGDC(dim=f[4], guide_ch=16)

        # 7. Asymmetric Hybrid U-Net++ Decoder:
        # Kênh nén khi upsample từ tầng dưới lên tầng trên
        self.r1 = nn.Conv2d(f[1], f[0], 1)
        self.r2 = nn.Conv2d(f[2], f[1], 1)
        self.r3 = nn.Conv2d(f[3], f[2], 1)
        self.r4 = nn.Conv2d(f[4], f[3], 1)

        # Column j=1
        self.conv0_1 = SpatialDecoderBlock(f[0] * 2, f[0])  # Level 0 (128x128): Spatial Dense
        self.conv1_1 = GhostDecoderBlock(f[1] * 2, f[1])    # Level 1 (64x64):   Ghost
        self.conv2_1 = GhostDecoderBlock(f[2] * 2, f[2])    # Level 2 (32x32):   Ghost
        self.conv3_1 = GhostDecoderBlock(f[3] * 2, f[3])    # Level 3 (16x16):   Ghost

        # Column j=2
        self.conv0_2 = SpatialDecoderBlock(f[0] * 3, f[0])  # Level 0 (128x128): Spatial Dense
        self.conv1_2 = GhostDecoderBlock(f[1] * 3, f[1])    # Level 1 (64x64):   Ghost
        self.conv2_2 = GhostDecoderBlock(f[2] * 3, f[2])    # Level 2 (32x32):   Ghost

        # Column j=3
        self.conv0_3 = SpatialDecoderBlock(f[0] * 4, f[0])  # Level 0 (128x128): Spatial Dense
        self.conv1_3 = GhostDecoderBlock(f[1] * 4, f[1])    # Level 1 (64x64):   Ghost

        # Column j=4
        self.conv0_4 = SpatialDecoderBlock(f[0] * 5, f[0])  # Level 0 (128x128): Spatial Dense

        # 8. Multi-Scale Feature Aggregation (MFA Head) + CBAM + Gate + Refinement
        self.fuse_head = nn.Sequential(
            nn.Conv2d(f[0] * 3, f[0], 1, bias=False),
            nn.InstanceNorm2d(f[0], affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.att = CBAM(f[0])
        self.boundary_gate = AdaptiveBoundaryGate(in_ch=f[0])
        self.refine = RefinementHead(in_ch=f[0], num_classes=num_classes)

        # 9. Multi-Level Deep Supervision Auxiliary Heads (giám sát phụ tại x0_1, x0_2, x0_3)
        self.aux_head1 = nn.Conv2d(f[0], num_classes, 1)
        self.aux_head2 = nn.Conv2d(f[0], num_classes, 1)
        self.aux_head3 = nn.Conv2d(f[0], num_classes, 1)

    def _up(self, src, target_hw):
        return F.interpolate(src, size=target_hw, mode='bilinear', align_corners=False)

    def forward(self, x):
        H_in, W_in = x.shape[2], x.shape[3]

        # Bước 1: Trích xuất đặc trưng đa phân giải
        x0_0 = self.stem(x)                   # (B, 64, 128, 128) - Cục bộ siêu nét H/2
        s1, s2, s3, s4 = self.encoder(x)      # MiT-B0 Stages 1-4

        x1_0 = self.adapt1(s1)                # (B, 64, 64, 64)   - H/4
        x2_0 = self.adapt2(s2)                # (B, 128, 32, 32)  - H/8
        x3_0 = self.adapt3(s3)                # (B, 256, 16, 16)  - H/16
        x4_0 = self.context(self.adapt4(s4))  # (B, 512, 8, 8)    - Multi-scale context

        # Bước 2: Trích xuất bản đồ biên & Guidance ở độ phân giải 128x128
        edge_map_raw, guidance = self.sge(x4_0, x0_0)

        # Bước 3: Điều hướng biên qua SGDC
        x0_ref = self.sgdc0(x0_0, guidance)
        x1_ref = self.sgdc1(x1_0, guidance)
        x2_ref = self.sgdc2(x2_0, guidance)
        x3_ref = self.sgdc3(x3_0, guidance)
        x4_ref = self.sgdc4(x4_0, guidance)

        # Bước 4: Asymmetric Hybrid U-Net++ Dense Skip Connections
        # Cột j=1
        x0_1 = self.conv0_1(torch.cat([x0_ref, self._up(self.r1(x1_ref), x0_ref.shape[2:])], 1))
        x1_1 = self.conv1_1(torch.cat([x1_ref, self._up(self.r2(x2_ref), x1_ref.shape[2:])], 1))
        x2_1 = self.conv2_1(torch.cat([x2_ref, self._up(self.r3(x3_ref), x2_ref.shape[2:])], 1))
        x3_1 = self.conv3_1(torch.cat([x3_ref, self._up(self.r4(x4_ref), x3_ref.shape[2:])], 1))

        # Cột j=2
        x0_2 = self.conv0_2(torch.cat([x0_ref, x0_1, self._up(self.r1(x1_1), x0_ref.shape[2:])], 1))
        x1_2 = self.conv1_2(torch.cat([x1_ref, x1_1, self._up(self.r2(x2_1), x1_ref.shape[2:])], 1))
        x2_2 = self.conv2_2(torch.cat([x2_ref, x2_1, self._up(self.r3(x3_1), x2_ref.shape[2:])], 1))

        # Cột j=3
        x0_3 = self.conv0_3(torch.cat([x0_ref, x0_1, x0_2, self._up(self.r1(x1_2), x0_ref.shape[2:])], 1))
        x1_3 = self.conv1_3(torch.cat([x1_ref, x1_1, x1_2, self._up(self.r2(x2_2), x1_ref.shape[2:])], 1))

        # Cột j=4
        x0_4 = self.conv0_4(torch.cat([x0_ref, x0_1, x0_2, x0_3,
                                        self._up(self.r1(x1_3), x0_ref.shape[2:])], 1))

        # Bước 5: Multi-Scale Feature Aggregation (x0_2, x0_3, x0_4) + CBAM
        fused_top = self.fuse_head(torch.cat([x0_2, x0_3, x0_4], dim=1))
        x_att = self.att(fused_top)

        # Bước 6: Adaptive Boundary Gate (tương tác biên an toàn, không dính cụm)
        x_gated = self.boundary_gate(x_att, edge_map_raw)

        # Bước 7: Refinement Head và Xuất kết quả
        out = self.refine(x_gated, target_hw=(H_in, W_in))
        edge_map = F.interpolate(edge_map_raw, size=(H_in, W_in), mode='bilinear',
                                 align_corners=False, antialias=True)

        # Deep Supervision trong quá trình huấn luyện: giám sát cả 3 cột trung gian x0_3, x0_2, x0_1
        if self.training and self.deep_supervision:
            aux1 = F.interpolate(self.aux_head1(x0_1), size=(H_in, W_in), mode='bilinear', align_corners=False)
            aux2 = F.interpolate(self.aux_head2(x0_2), size=(H_in, W_in), mode='bilinear', align_corners=False)
            aux3 = F.interpolate(self.aux_head3(x0_3), size=(H_in, W_in), mode='bilinear', align_corners=False)
            return (out, aux3, aux2, aux1), edge_map

        return out, edge_map

    @torch.no_grad()
    def forward_tta(self, x):
        """
        Test-Time Augmentation (TTA) cho đánh giá kiểm thử y tế đạt độ chính xác tối đa:
        Lấy trung bình xác suất của 4 biến thể không gian (gốc, lật ngang, lật dọc, lật 2 chiều).
        """
        was_training = self.training
        self.eval()

        # 1. Ảnh gốc
        out1, edge1 = self.forward(x)

        # 2. Lật ngang (Horizontal Flip)
        out2, edge2 = self.forward(torch.flip(x, dims=[-1]))
        out2 = torch.flip(out2, dims=[-1])
        edge2 = torch.flip(edge2, dims=[-1])

        # 3. Lật dọc (Vertical Flip)
        out3, edge3 = self.forward(torch.flip(x, dims=[-2]))
        out3 = torch.flip(out3, dims=[-2])
        edge3 = torch.flip(edge3, dims=[-2])

        # 4. Lật 2 chiều (HV Flip)
        out4, edge4 = self.forward(torch.flip(x, dims=[-1, -2]))
        out4 = torch.flip(out4, dims=[-1, -2])
        edge4 = torch.flip(edge4, dims=[-1, -2])

        out_avg = (out1 + out2 + out3 + out4) / 4.0
        edge_avg = (edge1 + edge2 + edge3 + edge4) / 4.0

        if was_training:
            self.train()

        return out_avg, edge_avg


# ==============================================================
# PHẦN 9: PRETRAINED WEIGHTS
# ==============================================================

def load_mit_b0_weights(encoder, ckpt_path=None):
    """Nạp trọng số ImageNet-1k chính thức cho MiT-B0 Encoder."""
    import urllib.request, io
    loaded = False

    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    candidates = [
        ckpt_path,
        'mit_b0_imagenet.pth',
        os.path.join(script_dir, 'mit_b0_imagenet.pth'),
        '/kaggle/working/mit_b0_imagenet.pth',
        '/kaggle/input/models/haanma/seg-pre/other/default/1/mit_b0_imagenet.pth',
        '/kaggle/input/models/haanma/seg2/other/default/1/mit_b0_imagenet.pth',
        '/kaggle/input/models/haanma/seg3/other/default/1/mit_b0_imagenet.pth',
        '/kaggle/input/models/haanma/seg4/other/default/1/mit_b0_imagenet.pth',
    ]
    for c in candidates:
        if c and os.path.exists(c):
            try:
                sd = torch.load(c, map_location='cpu')
                encoder.load_state_dict(sd, strict=True)
                print(f"[SUCCESS] Loaded ImageNet Pretrained Weights from: {c}")
                loaded = True
                break
            except Exception:
                pass

    if not loaded:
        try:
            print("[INFO] Downloading ImageNet Pretrained Weights from HuggingFace (nvidia/mit-b0)...")
            url = "https://huggingface.co/nvidia/mit-b0/resolve/main/pytorch_model.bin"
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                hf_sd = torch.load(io.BytesIO(resp.read()), map_location='cpu')

            our_sd = {}
            for i in range(4):
                our_sd[f"patch_embeds.{i}.proj.weight"] = hf_sd[f"segformer.encoder.patch_embeddings.{i}.proj.weight"]
                our_sd[f"patch_embeds.{i}.proj.bias"] = hf_sd[f"segformer.encoder.patch_embeddings.{i}.proj.bias"]
                our_sd[f"patch_embeds.{i}.norm.weight"] = hf_sd[f"segformer.encoder.patch_embeddings.{i}.layer_norm.weight"]
                our_sd[f"patch_embeds.{i}.norm.bias"] = hf_sd[f"segformer.encoder.patch_embeddings.{i}.layer_norm.bias"]
                our_sd[f"norms.{i}.weight"] = hf_sd[f"segformer.encoder.layer_norm.{i}.weight"]
                our_sd[f"norms.{i}.bias"] = hf_sd[f"segformer.encoder.layer_norm.{i}.bias"]

                n_blks = MiTB0Encoder.NUM_LAYERS[i]
                for j in range(n_blks):
                    pour = f"stages.{i}.{j}"
                    phf  = f"segformer.encoder.block.{i}.{j}"

                    our_sd[f"{pour}.norm1.weight"] = hf_sd[f"{phf}.layer_norm_1.weight"]
                    our_sd[f"{pour}.norm1.bias"] = hf_sd[f"{phf}.layer_norm_1.bias"]
                    our_sd[f"{pour}.attn.q.weight"] = hf_sd[f"{phf}.attention.self.query.weight"]
                    our_sd[f"{pour}.attn.q.bias"] = hf_sd[f"{phf}.attention.self.query.bias"]

                    kw = hf_sd[f"{phf}.attention.self.key.weight"]
                    vw = hf_sd[f"{phf}.attention.self.value.weight"]
                    our_sd[f"{pour}.attn.kv.weight"] = torch.cat([kw, vw], dim=0)

                    kb = hf_sd[f"{phf}.attention.self.key.bias"]
                    vb = hf_sd[f"{phf}.attention.self.value.bias"]
                    our_sd[f"{pour}.attn.kv.bias"] = torch.cat([kb, vb], dim=0)

                    our_sd[f"{pour}.attn.proj.weight"] = hf_sd[f"{phf}.attention.output.dense.weight"]
                    our_sd[f"{pour}.attn.proj.bias"] = hf_sd[f"{phf}.attention.output.dense.bias"]

                    if f"{phf}.attention.self.sr.weight" in hf_sd:
                        srw = hf_sd[f"{phf}.attention.self.sr.weight"]
                        if i in [0, 1]:
                            srw = F.interpolate(srw, size=(2, 2), mode='bilinear', align_corners=False)
                        our_sd[f"{pour}.attn.sr.weight"] = srw
                        our_sd[f"{pour}.attn.sr.bias"] = hf_sd[f"{phf}.attention.self.sr.bias"]
                        our_sd[f"{pour}.attn.norm.weight"] = hf_sd[f"{phf}.attention.self.layer_norm.weight"]
                        our_sd[f"{pour}.attn.norm.bias"] = hf_sd[f"{phf}.attention.self.layer_norm.bias"]
                    our_sd[f"{pour}.norm2.weight"] = hf_sd[f"{phf}.layer_norm_2.weight"]
                    our_sd[f"{pour}.norm2.bias"] = hf_sd[f"{phf}.layer_norm_2.bias"]
                    our_sd[f"{pour}.ffn.fc1.weight"] = hf_sd[f"{phf}.mlp.dense1.weight"]
                    our_sd[f"{pour}.ffn.fc1.bias"] = hf_sd[f"{phf}.mlp.dense1.bias"]
                    our_sd[f"{pour}.ffn.dwconv.dwconv.weight"] = hf_sd[f"{phf}.mlp.dwconv.dwconv.weight"]
                    our_sd[f"{pour}.ffn.dwconv.dwconv.bias"] = hf_sd[f"{phf}.mlp.dwconv.dwconv.bias"]
                    our_sd[f"{pour}.ffn.fc2.weight"] = hf_sd[f"{phf}.mlp.dense2.weight"]
                    our_sd[f"{pour}.ffn.fc2.bias"] = hf_sd[f"{phf}.mlp.dense2.bias"]
            encoder.load_state_dict(our_sd, strict=True)
            print("[SUCCESS] Loaded ImageNet Pretrained Weights from HuggingFace!")
            loaded = True
        except Exception as e:
            print(f"[WARNING] Could not load ImageNet weights ({e}), training from scratch.")


# Aliases
SegFormer8 = SGDNet
SegFormerUnified = SGDNet
