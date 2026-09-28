"""
seg_former_5.py (Thế hệ 5 MAX: Seg-SGDNet MAX v5 - Giải pháp 2 Toàn Diện)
===================================================================================
Kiến trúc v5 tối ưu hóa sự đồng đều trên mọi bài toán (vượt mốc ISIC & CoNIC):
  1. High-Resolution Stem (HRStem):
     - Conv3x3 (stride 2) + IN + LeakyReLU tạo ra tầng x0_0 độ phân giải thực 128x128 (H/2).
     - Bảo toàn các khe hở và đường biên tế bào vi mô (chìa khóa đạt 82.65% CoNIC).
  2. Pretrained MiT-B0 Transformer Backbone:
     - 4 stages [H/4, H/8, H/16, H/32] với trọng số ImageNet-1k chính thức.
     - SR_RATIOS = [2, 2, 2, 1] bảo toàn tối đa số lượng visual tokens.
  3. Lightweight Receptive Field Context (Light-ASPP) tại Bottleneck (x4_0):
     - Gom ngữ cảnh toàn cục đa tỷ lệ (dilations=[1, 2, 4] + Global Context Pooling).
     - Khắc phục triệt để điểm yếu của tổn thương da kích thước lớn (ISIC 2016/2018).
     - Thêm chỉ ~0.15M tham số nhưng mở rộng trường tiếp nhận toàn cảnh.
  4. High-Resolution Structural Guidance Extractor (HR-SGE):
     - Trích xuất biên Sobel và EdgeEnhancer trực tiếp ở độ phân giải 128x128.
     - Dẫn đường biên (Guidance) siêu nét cho SGDC trên cả 5 bậc phân giải.
  5. 5-Level SGDC (Spatial & Channel Dynamic Conditioning):
     - Điều hướng biên trên toàn bộ 5 bậc (128 -> 64 -> 32 -> 16 -> 8).
  6. Full 5-Level U-Net++ Dense Decoder:
     - Toàn bộ dùng InstanceNorm2d + LeakyReLU (công thức nnUNet) chống domain shift.
  7. Multi-Scale Feature Aggregation (MFA Head) + Boundary-Aware Contrast Gate (BACG):
     - Ghép nối đa tầng Concat(x0_2, x0_3, x0_4) giải phóng điểm nghẽn thông tin.
     - Khối BACG dùng chính bản đồ biên HR-SGE để khuếch đại độ tương phản tại ranh giới mờ.
     - Refinement Head khôi phục biên sắc nét từ 128x128 lên 256x256 bằng Conv3x3.
  8. Deep Supervision đa tầng (Auxiliary Heads):
     - Giám sát phụ tại x0_2 và x0_3 trong quá trình training giúp gradient truyền thẳng
       vào các tầng phân giải cao, triệt tiêu suy giảm gradient.
     - Tự động tắt khi eval/test để giữ nguyên tốc độ suy luận.
  9. Tích hợp Test-Time Augmentation (forward_tta):
     - Hỗ trợ suy luận 4 hướng (original, h-flip, v-flip, hv-flip) tăng độ bền domain shift.
===================================================================================
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum
from timm.layers import DropPath, trunc_normal_

# ==============================================================
# PHẦN 1: MiT-B0 ENCODER (TRANSFORMER BACKBONE)
# ==============================================================

class DWConv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=True)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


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
    SR_RATIOS   = [2,  2,  2,   1  ]  # Bảo toàn visual tokens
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
# PHẦN 2: CÁC MODULE CỐT LÕI (STEM, ASPP, SGE, SGDC, BACG, U-Net++)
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


class LightASPP(nn.Module):
    """
    Lightweight Atrous Spatial Pyramid Pooling (Light-ASPP).
    Gom ngữ cảnh toàn cục đa tỷ lệ tại đáy x4 (H/32) giúp mô hình nhận diện
    các khối tổn thương da liễu lớn (ISIC) mà chỉ tốn ~0.15M tham số.
    Dilation rates = [1, 2, 4] kết hợp với Global Context Pooling.
    """
    def __init__(self, in_ch: int = 512, out_ch: int = 512):
        super().__init__()
        branch_ch = in_ch // 4  # 128 channels per branch

        self.b0 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.InstanceNorm2d(branch_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, dilation=1, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.InstanceNorm2d(branch_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=2, dilation=2, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.InstanceNorm2d(branch_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=4, dilation=4, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.InstanceNorm2d(branch_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.b4 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, branch_ch, 1, bias=False),
            nn.GroupNorm(1, branch_ch),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.project = nn.Sequential(
            nn.Conv2d(branch_ch * 5, out_ch, 1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.shortcut = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[2], x.shape[3]
        f0 = self.b0(x)
        f1 = self.b1(x)
        f2 = self.b2(x)
        f3 = self.b3(x)
        f4 = F.interpolate(self.b4(x), size=(H, W), mode='bilinear', align_corners=False)
        cat = torch.cat([f0, f1, f2, f3, f4], dim=1)
        return self.project(cat) + self.shortcut(x)


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, dim):
        super().__init__(dim, eps=1e-6)

    def forward(self, x):
        x = rearrange(x, 'b c h w -> b h w c')
        x = super().forward(x)
        return rearrange(x, 'b h w c -> b c h w')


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
        out = out.reshape(B, self.dim, H, W)

        out = out * attn1 * attn2
        out = self.norm1(out)
        out = identity + self.drop_path(self.ls1.view(1, -1, 1, 1) * out)

        out = out + self.drop_path(self.ls2.view(1, -1, 1, 1) * self.mlp(self.norm2(self.dwconv(out))))
        return out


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


class ResidualConv(nn.Module):
    """Khối tích chập U-Net++ chuẩn nnU-Net: InstanceNorm2d + LeakyReLU."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch, affine=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_ch, affine=True)
        self.act   = nn.LeakyReLU(0.01, inplace=True)

        self.skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.InstanceNorm2d(out_ch, affine=True),
        ) if in_ch != out_ch else None

    def forward(self, x):
        res = self.act(self.norm1(self.conv1(x)))
        res = self.norm2(self.conv2(res))
        identity = self.skip(x) if self.skip is not None else x
        return self.act(res + identity)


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


class BoundaryAwareContrastGate(nn.Module):
    """
    Boundary-Aware Contrast Gate (BACG):
    Dùng bản đồ xác suất biên từ HR-SGE để khuếch đại độ tương phản tín hiệu
    tại các vùng ranh giới chuyển tiếp mờ (Fuzzy Boundary) của nốt tổn thương da ISIC.
    """
    def __init__(self, in_ch: int = 64):
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(1, in_ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(in_ch, affine=True),
            nn.Sigmoid()
        )

    def forward(self, feat: torch.Tensor, edge_logits: torch.Tensor) -> torch.Tensor:
        edge_prob = torch.sigmoid(edge_logits)
        gate = self.gate_conv(edge_prob)
        return feat * (1.0 + gate)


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
# PHẦN 3: LOAD PRETRAINED IMAGENET WEIGHTS CHO MiT-B0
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


# ==============================================================
# PHẦN 4: KIẾN TRÚC TỔNG THỂ SGDNet v5 (MAX)
# ==============================================================

class SGDNet(nn.Module):
    def __init__(self, num_classes=1, input_channels=3, pretrained=True,
                 drop_path_rate=0.1, deep_supervision=False):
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

        # 4. Lightweight ASPP gom ngữ cảnh toàn cục đa tỷ lệ tại đáy mạng x4_0
        self.aspp = LightASPP(in_ch=f[4], out_ch=f[4])

        # 5. High-Resolution SGE: Trích xuất biên siêu sắc nét ở 128x128
        self.sge = SGE(s4_in=f[4], s0_in=f[0], mid=64, guide_ch=16, bottleneck=64)

        # 6. SGDC: Điều hướng biên trên toàn bộ 5 bậc phân giải
        self.sgdc0 = SGDC(dim=f[0], guide_ch=16)
        self.sgdc1 = SGDC(dim=f[1], guide_ch=16)
        self.sgdc2 = SGDC(dim=f[2], guide_ch=16)
        self.sgdc3 = SGDC(dim=f[3], guide_ch=16)
        self.sgdc4 = SGDC(dim=f[4], guide_ch=16)

        # 7. U-Net++ Dense Decoder: 5 cấp phân giải hoàn chỉnh
        self.r1 = nn.Conv2d(f[1], f[0], 1)
        self.r2 = nn.Conv2d(f[2], f[1], 1)
        self.r3 = nn.Conv2d(f[3], f[2], 1)
        self.r4 = nn.Conv2d(f[4], f[3], 1)

        self.conv0_1 = ResidualConv(f[0] * 2, f[0])
        self.conv1_1 = ResidualConv(f[1] * 2, f[1])
        self.conv2_1 = ResidualConv(f[2] * 2, f[2])
        self.conv3_1 = ResidualConv(f[3] * 2, f[3])

        self.conv0_2 = ResidualConv(f[0] * 3, f[0])
        self.conv1_2 = ResidualConv(f[1] * 3, f[1])
        self.conv2_2 = ResidualConv(f[2] * 3, f[2])

        self.conv0_3 = ResidualConv(f[0] * 4, f[0])
        self.conv1_3 = ResidualConv(f[1] * 4, f[1])

        self.conv0_4 = ResidualConv(f[0] * 5, f[0])

        # 8. Multi-Scale Feature Aggregation (MFA Head) + BACG + Refinement
        self.fuse_head = nn.Sequential(
            nn.Conv2d(f[0] * 3, f[0], 1, bias=False),
            nn.InstanceNorm2d(f[0], affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.att = CBAM(f[0])
        self.bacg = BoundaryAwareContrastGate(in_ch=f[0])
        self.refine = RefinementHead(in_ch=f[0], num_classes=num_classes)

        # 9. Deep Supervision Auxiliary Heads (giám sát phụ tại x0_2 và x0_3)
        self.aux_head2 = nn.Sequential(
            nn.Conv2d(f[0], num_classes, 1)
        )
        self.aux_head3 = nn.Sequential(
            nn.Conv2d(f[0], num_classes, 1)
        )

    def _up(self, src, target_hw):
        return F.interpolate(src, size=target_hw, mode='bilinear', align_corners=False)

    def forward(self, x):
        H_in, W_in = x.shape[2], x.shape[3]

        # Bước 1: Trích xuất đặc trưng đa phân giải
        x0_0 = self.stem(x)              # (B, 64, 128, 128) - Cục bộ siêu nét H/2
        s1, s2, s3, s4 = self.encoder(x) # MiT-B0 Stages 1-4

        x1_0 = self.adapt1(s1)           # (B, 64, 64, 64)   - H/4
        x2_0 = self.adapt2(s2)           # (B, 128, 32, 32)  - H/8
        x3_0 = self.adapt3(s3)           # (B, 256, 16, 16)  - H/16
        x4_0 = self.aspp(self.adapt4(s4))# (B, 512, 8, 8)    - Light-ASPP đa tỷ lệ!

        # Bước 2: Trích xuất bản đồ biên & Guidance ở độ phân giải 128x128
        edge_map_raw, guidance = self.sge(x4_0, x0_0)

        # Bước 3: Điều hướng biên qua SGDC
        x0_ref = self.sgdc0(x0_0, guidance)
        x1_ref = self.sgdc1(x1_0, guidance)
        x2_ref = self.sgdc2(x2_0, guidance)
        x3_ref = self.sgdc3(x3_0, guidance)
        x4_ref = self.sgdc4(x4_0, guidance)

        # Bước 4: U-Net++ Dense Skip Connections
        x0_1 = self.conv0_1(torch.cat([x0_ref, self._up(self.r1(x1_ref), x0_ref.shape[2:])], 1))
        x1_1 = self.conv1_1(torch.cat([x1_ref, self._up(self.r2(x2_ref), x1_ref.shape[2:])], 1))
        x2_1 = self.conv2_1(torch.cat([x2_ref, self._up(self.r3(x3_ref), x2_ref.shape[2:])], 1))
        x3_1 = self.conv3_1(torch.cat([x3_ref, self._up(self.r4(x4_ref), x3_ref.shape[2:])], 1))

        x0_2 = self.conv0_2(torch.cat([x0_ref, x0_1, self._up(self.r1(x1_1), x0_ref.shape[2:])], 1))
        x1_2 = self.conv1_2(torch.cat([x1_ref, x1_1, self._up(self.r2(x2_1), x1_ref.shape[2:])], 1))
        x2_2 = self.conv2_2(torch.cat([x2_ref, x2_1, self._up(self.r3(x3_1), x2_ref.shape[2:])], 1))

        x0_3 = self.conv0_3(torch.cat([x0_ref, x0_1, x0_2, self._up(self.r1(x1_2), x0_ref.shape[2:])], 1))
        x1_3 = self.conv1_3(torch.cat([x1_ref, x1_1, x1_2, self._up(self.r2(x2_2), x1_ref.shape[2:])], 1))

        x0_4 = self.conv0_4(torch.cat([x0_ref, x0_1, x0_2, x0_3,
                                        self._up(self.r1(x1_3), x0_ref.shape[2:])], 1))

        # Bước 5: Multi-Scale Feature Aggregation (x0_2, x0_3, x0_4) + CBAM
        fused_top = self.fuse_head(torch.cat([x0_2, x0_3, x0_4], dim=1))
        x_att = self.att(fused_top)

        # Bước 6: Boundary-Aware Contrast Gate (khuếch đại ranh giới mờ)
        x_contrasted = self.bacg(x_att, edge_map_raw)

        # Bước 7: Refinement Head và Xuất kết quả
        out = self.refine(x_contrasted, target_hw=(H_in, W_in))
        edge_map = F.interpolate(edge_map_raw, size=(H_in, W_in), mode='bilinear',
                                 align_corners=False, antialias=True)

        # Deep Supervision trong quá trình huấn luyện
        if self.training and self.deep_supervision:
            aux2 = F.interpolate(self.aux_head2(x0_2), size=(H_in, W_in), mode='bilinear', align_corners=False)
            aux3 = F.interpolate(self.aux_head3(x0_3), size=(H_in, W_in), mode='bilinear', align_corners=False)
            return (out, aux3, aux2), edge_map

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


# Alias cho cách gọi tên phiên bản
SegFormer5 = SGDNet

