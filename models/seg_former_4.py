"""
seg_former_4.py (Thế hệ 4 MAX: Seg-SGDNet MAX v4)
===================================================================================
Kiến trúc v4 đột phá toàn diện để vượt qua toàn bộ benchmark của bài báo shi26a.pdf:
  1. High-Resolution Stem (HRStem):
     - Conv3x3 (stride 2) + IN + LeakyReLU tạo ra tầng x0_0 độ phân giải thực 128x128 (H/2).
     - Bổ sung Inductive Bias cục bộ siêu sắc nét (khắc phục điểm yếu chí mạng của SegFormer
       khi nén trực tiếp xuống 64x64 làm mất khe hở tế bào vi mô trong CoNIC).
  2. Pretrained MiT-B0 Transformer Backbone:
     - 4 stages [H/4, H/8, H/16, H/32] với trọng số ImageNet-1k chính thức.
     - SR_RATIOS = [2, 2, 2, 1] bảo toàn tối đa số lượng visual tokens.
  3. High-Resolution Structural Guidance Extractor (HR-SGE):
     - Trích xuất biên Sobel và EdgeEnhancer trực tiếp ở độ phân giải 128x128.
     - Dẫn đường biên (Guidance) siêu nét cho SGDC trên cả 5 bậc phân giải.
  4. Full 5-Level U-Net++ Dense Decoder:
     - Hoạt động trên 5 cấp kích thước: 128 -> 64 -> 32 -> 16 -> 8.
     - Toàn bộ dùng InstanceNorm2d + LeakyReLU (công thức nnUNet) chống domain shift.
  5. Multi-Scale Feature Aggregation (MFA Head) + Conv Refinement:
     - Hội tụ đặc trưng từ các nút x0_2, x0_3, x0_4 tại độ phân giải 128x128.
     - CBAM định hướng vùng chú ý tế bào/tổn thương.
     - Refinement Head khôi phục biên sắc nét từ 128x128 lên 256x256 bằng Conv3x3.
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
# PHAN 1: MiT-B0 ENCODER (TRANSFORMER BACKBONE)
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
    EMBED_DIMS  = [32,  64,  160, 256]
    NUM_LAYERS  = [2,   2,   2,   2  ]
    NUM_HEADS   = [1,   2,   5,   8  ]
    SR_RATIOS   = [2,   2,   2,   1  ]
    MLP_RATIOS  = [4,   4,   4,   4  ]

    def __init__(self, in_channels: int = 3, drop_path_rate: float = 0.1):
        super().__init__()
        depths = self.NUM_LAYERS
        total_depth = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]

        self.patch_embeds = nn.ModuleList()
        self.blocks       = nn.ModuleList()
        self.norms        = nn.ModuleList()

        cur = 0
        for i in range(4):
            in_ch = in_channels if i == 0 else self.EMBED_DIMS[i - 1]
            patch_size = 7 if i == 0 else 3
            stride     = 4 if i == 0 else 2
            self.patch_embeds.append(
                OverlapPatchEmbed(in_ch, self.EMBED_DIMS[i], patch_size, stride)
            )

            stage_blocks = nn.ModuleList([
                MiTBlock(
                    dim       = self.EMBED_DIMS[i],
                    num_heads = self.NUM_HEADS[i],
                    mlp_ratio = self.MLP_RATIOS[i],
                    sr_ratio  = self.SR_RATIOS[i],
                    drop_path = dpr[cur + j],
                )
                for j in range(depths[i])
            ])
            self.blocks.append(stage_blocks)
            cur += depths[i]

            self.norms.append(nn.LayerNorm(self.EMBED_DIMS[i], eps=1e-6))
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

    def forward(self, x: torch.Tensor):
        B = x.shape[0]
        outs = []
        for i in range(4):
            x, H, W = self.patch_embeds[i](x)
            for blk in self.blocks[i]:
                x = blk(x, H, W)
            x = self.norms[i](x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


# ==============================================================
# PHAN 2: HIGH-RESOLUTION STEM (128x128) & nnUNet MODULES
# ==============================================================

class HRStem(nn.Module):
    """
    High-Resolution Stem:
    Trích xuất đặc trưng cục bộ ở độ phân giải thực H/2 (128x128).
    Bổ sung inductive bias cục bộ mà Transformer MiT-B0 bị thiếu ở tầng đầu tiên.
    Sử dụng InstanceNorm2d + LeakyReLU(0.01) theo chuẩn nnUNet.
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        mid_ch = out_channels // 2  # 32
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, mid_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(mid_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(mid_ch, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class _DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * rand.floor()


class LayerNorm2d(nn.LayerNorm):
    def __init__(self, dim):
        super().__init__(dim, eps=1e-6)
    def forward(self, x):
        x = rearrange(x, 'b c h w -> b h w c')
        x = super().forward(x)
        return rearrange(x, 'b h w c -> b c h w')


class SGDC(nn.Module):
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

        self.drop_path = _DropPath(drop_path) if drop_path else nn.Identity()
        self.ls1 = nn.Parameter(ls_init * torch.ones(dim))
        self.ls2 = nn.Parameter(ls_init * torch.ones(dim))

    def forward(self, x, g):
        identity = x
        g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=False, antialias=True)
        g = self.proj_guidance(g)
        w = self.attn(x + g)
        attn1, attn2, kernel = torch.split(w, [self.dim, self.dim, self.h * self.k_area], dim=1)
        x1 = self.dwconv(x * torch.sigmoid(attn1))
        patches = F.unfold(self.norm1(x), kernel_size=self.k, padding=self.k // 2)
        patches = rearrange(patches, 'b (h c k) l -> b h c k l',
                            h=self.h, c=self.dim // self.h, k=self.k_area)
        kernel = rearrange(kernel, 'b (h k) hgt wdt -> b h k (hgt wdt)', h=self.h)
        kernel = F.softmax(kernel, dim=2)
        out = einsum(patches, kernel, 'b h c k l, b h k l -> b h c l')
        out = rearrange(out, 'b h c l -> b (h c) l')
        out = F.fold(out, output_size=x.shape[-2:], kernel_size=1)
        x2 = out * torch.sigmoid(attn2)
        y = x1 + x2
        x = identity + self.drop_path(self.ls1.view(1, -1, 1, 1) * y)
        y2 = self.mlp(self.norm2(x))
        return x + self.drop_path(self.ls2.view(1, -1, 1, 1) * y2)


class ConvINLReLU(nn.Module):
    """(nnUNet) Conv2d + InstanceNorm2d + LeakyReLU"""
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=bias)
        self.inorm = nn.InstanceNorm2d(out_chan, affine=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x):
        return self.lrelu(self.inorm(self.conv(x)))


class BottleneckRefiner(nn.Module):
    """(nnUNet) Bottleneck Refiner voi InstanceNorm va LeakyReLU"""
    def __init__(self, channels, reduction_ratio=4):
        super().__init__()
        reduced = channels // reduction_ratio
        self.refine = nn.Sequential(
            nn.Conv2d(channels, reduced, 1, bias=False),
            nn.InstanceNorm2d(reduced, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            
            nn.Conv2d(reduced, reduced, 3, padding=1, bias=False),
            nn.InstanceNorm2d(reduced, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            
            nn.Conv2d(reduced, channels, 1, bias=False),
            nn.InstanceNorm2d(channels, affine=True)
        )
        self.lrelu = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.lrelu(x + self.refine(x))


class EdgeEnhancer(nn.Module):
    """2 lop CNN 3x3 cuc bo de tang cuong ranh gioi cao tan cho te bao vi mo."""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.in1   = nn.InstanceNorm2d(channels, affine=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.in2   = nn.InstanceNorm2d(channels, affine=True)
        self.lrelu = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        residual = x
        x = self.lrelu(self.in1(self.conv1(x)))
        x = self.in2(self.conv2(x))
        return self.lrelu(x + residual)


class SGE(nn.Module):
    """
    High-Resolution Structural Guidance Extractor (HR-SGE):
    Trích xuất biên ở độ phân giải 128x128 từ x4 (8x8) và x0 (128x128).
    """
    def __init__(self, s4_in=512, s0_in=64, mid=64, guide_ch=16,
                 bottleneck=64, reduction_ratio=4):
        super().__init__()
        self.s4_proj = ConvINLReLU(s4_in, bottleneck, ks=1, padding=0)
        self.s0_proj = ConvINLReLU(s0_in, bottleneck, ks=1, padding=0)
        self.edge_enhance_s4 = EdgeEnhancer(bottleneck)
        self.edge_enhance_s0 = EdgeEnhancer(bottleneck)
        self._create_sobel_buffers(bottleneck)
        self.refine4 = BottleneckRefiner(bottleneck, reduction_ratio)
        self.refine0 = BottleneckRefiner(bottleneck, reduction_ratio)
        self.fuse = ConvINLReLU(bottleneck * 2, mid)
        self.out_edge_map = nn.Conv2d(mid, 1, 1, bias=False)
        self.out_guidance = nn.Conv2d(mid, guide_ch, 1, bias=False)

    def _create_sobel_buffers(self, ch):
        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32)
        self.register_buffer('weight_x', kx.view(1, 1, 3, 3).repeat(ch, 1, 1, 1), persistent=False)
        self.register_buffer('weight_y', ky.view(1, 1, 3, 3).repeat(ch, 1, 1, 1), persistent=False)

    def _apply_sobel(self, x, refiner):
        c = x.shape[1]
        gx = F.conv2d(x, self.weight_x, padding=1, groups=c)
        gy = F.conv2d(x, self.weight_y, padding=1, groups=c)
        mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return refiner(torch.sigmoid(mag) * x)

    def forward(self, x4, x0):
        s4 = self.edge_enhance_s4(self.s4_proj(x4))
        s0 = self.edge_enhance_s0(self.s0_proj(x0))
        s4 = self._apply_sobel(s4, self.refine4)
        s0 = self._apply_sobel(s0, self.refine0)
        s4 = F.interpolate(s4, size=s0.shape[2:], mode='bilinear', align_corners=False, antialias=True)
        fused = self.fuse(torch.cat([s4, s0], dim=1))
        return self.out_edge_map(fused), self.out_guidance(fused)


class ChannelAttention(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, in_ch // reduction, bias=False),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Linear(in_ch // reduction, in_ch, bias=False)
        )
        self.sig = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * self.sig(y)


class SpatialAttention(nn.Module):
    def __init__(self, kernel=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel, padding=kernel // 2, bias=False)
        self.sig = nn.Sigmoid()
    def forward(self, x):
        avg = torch.mean(x, 1, keepdim=True)
        mx, _ = torch.max(x, 1, keepdim=True)
        y = self.conv(torch.cat([avg, mx], dim=1))
        return x * self.sig(y)


class CBAM(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.ca = ChannelAttention(in_ch)
        self.sa = SpatialAttention()
    def forward(self, x):
        return self.sa(self.ca(x))


class ResidualConv(nn.Module):
    """(nnUNet) Residual Convolution với InstanceNorm2d và LeakyReLU"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.in1   = nn.InstanceNorm2d(out_ch, affine=True)
        
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.in2   = nn.InstanceNorm2d(out_ch, affine=True)
        
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else None
        self.skip_in = nn.InstanceNorm2d(out_ch, affine=True) if in_ch != out_ch else None

    def forward(self, x):
        out = F.leaky_relu(self.in1(self.conv1(x)), negative_slope=0.01)
        out = self.in2(self.conv2(out))
        if self.skip is not None:
            x = self.skip_in(self.skip(x))
        return F.leaky_relu(out + x, negative_slope=0.01)


class RefinementHead(nn.Module):
    """
    Khôi phục chi tiết biên từ 128x128 lên 256x256 bằng Conv3x3 + IN + LeakyReLU
    thay vì bilinear nội suy trực tiếp làm nhòe ranh giới tế bào.
    """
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
# PHAN 3: LOAD PRETRAINED IMAGENET WEIGHTS CHO MiT-B0
# ==============================================================

def load_mit_b0_weights(encoder, ckpt_path=None):
    """Nap trong so ImageNet-1k chinh thuc cho MiT-B0 Encoder."""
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
            except Exception as e:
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
                for j in range(2):
                    phf = f"segformer.encoder.block.{i}.{j}"
                    pour = f"blocks.{i}.{j}"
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
# PHAN 4: KIẾN TRÚC TỔNG THỂ SGDNet (MAX - Thế hệ 4)
# ==============================================================

class SGDNet(nn.Module):
    def __init__(self, num_classes=1, input_channels=3, pretrained=True,
                 drop_path_rate=0.1):
        super().__init__()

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

        # 4. High-Resolution SGE: Trích xuất biên siêu sắc nét ở 128x128
        self.sge = SGE(s4_in=f[4], s0_in=f[0], mid=64, guide_ch=16, bottleneck=64)

        # 5. SGDC: Điều hướng biên trên toàn bộ 5 bậc phân giải
        self.sgdc0 = SGDC(dim=f[0], guide_ch=16)
        self.sgdc1 = SGDC(dim=f[1], guide_ch=16)
        self.sgdc2 = SGDC(dim=f[2], guide_ch=16)
        self.sgdc3 = SGDC(dim=f[3], guide_ch=16)
        self.sgdc4 = SGDC(dim=f[4], guide_ch=16)

        # 6. U-Net++ Dense Decoder: 5 cấp phân giải hoàn chỉnh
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

        # 7. Multi-Scale Feature Aggregation (MFA Head) + CBAM + Refinement
        self.fuse_head = nn.Sequential(
            nn.Conv2d(f[0] * 3, f[0], 1, bias=False),
            nn.InstanceNorm2d(f[0], affine=True),
            nn.LeakyReLU(0.01, inplace=True)
        )
        self.att = CBAM(f[0])
        self.refine = RefinementHead(in_ch=f[0], num_classes=num_classes)

    def _up(self, src, target_hw):
        return F.interpolate(src, size=target_hw, mode='bilinear', align_corners=False)

    def forward(self, x):
        H_in, W_in = x.shape[2], x.shape[3]

        # Buoc 1: Trích xuất đặc trưng đa phân giải
        x0_0 = self.stem(x)              # (B, 64, 128, 128) - Cục bộ siêu nét H/2
        s1, s2, s3, s4 = self.encoder(x) # MiT-B0 Stages 1-4

        x1_0 = self.adapt1(s1)           # (B, 64, 64, 64)   - H/4
        x2_0 = self.adapt2(s2)           # (B, 128, 32, 32)  - H/8
        x3_0 = self.adapt3(s3)           # (B, 256, 16, 16)  - H/16
        x4_0 = self.adapt4(s4)           # (B, 512, 8, 8)    - H/32

        # Buoc 2: Trích xuất bản đồ biên & Guidance ở độ phân giải 128x128
        edge_map_raw, guidance = self.sge(x4_0, x0_0)

        # Buoc 3: Điều hướng biên qua SGDC
        x0_ref = self.sgdc0(x0_0, guidance)
        x1_ref = self.sgdc1(x1_0, guidance)
        x2_ref = self.sgdc2(x2_0, guidance)
        x3_ref = self.sgdc3(x3_0, guidance)
        x4_ref = self.sgdc4(x4_0, guidance)

        # Buoc 4: U-Net++ Dense Skip Connections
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

        # Buoc 5: Multi-Scale Feature Aggregation (x0_2, x0_3, x0_4) + CBAM
        fused_top = self.fuse_head(torch.cat([x0_2, x0_3, x0_4], dim=1))
        x_att = self.att(fused_top)

        # Buoc 6: Refinement Head và Xuất kết quả
        out = self.refine(x_att, target_hw=(H_in, W_in))
        edge_map = F.interpolate(edge_map_raw, size=(H_in, W_in), mode='bilinear',
                                 align_corners=False, antialias=True)

        return out, edge_map
