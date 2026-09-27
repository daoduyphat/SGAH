import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum
from timm.layers import DropPath
from torchvision.models import resnet34, ResNet34_Weights


# phan 1: cac module co so

# ----------------- 1. sgdc module -----------------
class LayerNorm2d(nn.LayerNorm):
    def __init__(self, dim):
        super().__init__(dim, eps=1e-6)

    def forward(self, x):
        x = rearrange(x, 'b c h w -> b h w c')
        x = super().forward(x)
        return rearrange(x, 'b h w c -> b c h w')


class SGDC(nn.Module):
    # khoi structure-guided dynamic convolution
    # nhan dac trung tho tu resnet va ban do huong dan tu sge de got giua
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

        # su dung antialias=True de chong rang cua khi interpolate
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


# ----------------- 2. sge module -----------------
class ConvBNReLU(nn.Module):
    def __init__(self, in_chan, out_chan, ks=3, stride=1, padding=1, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_chan, out_chan, kernel_size=ks, stride=stride, padding=padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_chan)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class BottleneckRefiner(nn.Module):
    def __init__(self, channels, reduction_ratio=4):
        super().__init__()
        reduced = channels // reduction_ratio
        self.refine = nn.Sequential(
            nn.Conv2d(channels, reduced, 1, bias=False),
            nn.BatchNorm2d(reduced),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, reduced, 3, padding=1, bias=False),
            nn.BatchNorm2d(reduced),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.refine(x))


class SGE(nn.Module):
    # structural guidance extractor
    # nhan dac trung sau (layer4) va dac trung nong (layer1) tu encoder de trich xuat vien
    def __init__(self, s4_in=512, s1_in=64, mid=256, guide_ch=16,
                 bottleneck=256, reduction_ratio=4):
        super().__init__()
        self.s4_proj = ConvBNReLU(s4_in, bottleneck, ks=1, padding=0)
        self.s1_proj = ConvBNReLU(s1_in, bottleneck, ks=1, padding=0)

        self._create_sobel_buffers(bottleneck)
        self.refine4 = BottleneckRefiner(bottleneck, reduction_ratio)
        self.refine1 = BottleneckRefiner(bottleneck, reduction_ratio)

        self.fuse = ConvBNReLU(bottleneck * 2, mid)
        self.out_edge_map = nn.Conv2d(mid, 1, 1, bias=False)
        self.out_guidance = nn.Conv2d(mid, guide_ch, 1, bias=False)

    def _create_sobel_buffers(self, ch):
        # sobel depthwise (groups=ch), persistent=False de khong luu vao checkpoint
        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32)

        weight_x = kx.view(1, 1, 3, 3).repeat(ch, 1, 1, 1)
        weight_y = ky.view(1, 1, 3, 3).repeat(ch, 1, 1, 1)

        self.register_buffer('weight_x', weight_x, persistent=False)
        self.register_buffer('weight_y', weight_y, persistent=False)

    def _apply_sobel(self, x, refiner):
        c = x.shape[1]
        gx = F.conv2d(x, self.weight_x, padding=1, groups=c)
        gy = F.conv2d(x, self.weight_y, padding=1, groups=c)
        # them 1e-6 vao duoi can de tranh loi gradient nan o vung nen den
        mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return refiner(torch.sigmoid(mag) * x)

    def forward(self, x4, x1):
        s4 = self.s4_proj(x4)
        s1 = self.s1_proj(x1)

        s4 = self._apply_sobel(s4, self.refine4)
        s1 = self._apply_sobel(s1, self.refine1)

        s4 = F.interpolate(s4, size=s1.shape[2:], mode='bilinear', align_corners=False, antialias=True)
        fused = self.fuse(torch.cat([s4, s1], dim=1))

        edge_map = self.out_edge_map(fused)
        guidance = self.out_guidance(fused)
        return edge_map, guidance


# ----------------- 3. resnet backbone & unet++ utils -----------------
class ChannelAttention(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, in_ch // reduction, bias=False),
            nn.ReLU(inplace=True),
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
        y = torch.cat([avg, mx], dim=1)
        y = self.conv(y)
        return x * self.sig(y)


class CBAM(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.ca = ChannelAttention(in_ch)
        self.sa = SpatialAttention()

    def forward(self, x):
        return self.sa(self.ca(x))


class ResidualConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else None
        self.skip_bn = nn.BatchNorm2d(out_ch) if in_ch != out_ch else None

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.skip is not None:
            x = self.skip_bn(self.skip(x))
        return F.relu(out + x)


class ResNet34Encoder(nn.Module):
    def __init__(self, input_channels=3, pretrained=True):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        resnet = resnet34(weights=weights)

        if input_channels != 3:
            w = resnet.conv1.weight
            new = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            if pretrained and input_channels == 1:
                new.weight = nn.Parameter(w.mean(1, keepdim=True))
            resnet.conv1 = new

        self.conv1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.pool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

    def forward(self, x):
        x0 = self.conv1(x)  # 1/2 resolution (64 ch)
        x1 = self.layer1(self.pool(x0))  # 1/4 resolution (64 ch)
        x2 = self.layer2(x1)  # 1/8 resolution (128 ch)
        x3 = self.layer3(x2)  # 1/16 resolution (256 ch)
        x4 = self.layer4(x3)  # 1/32 resolution (512 ch)
        return x0, x1, x2, x3, x4


# phan 2: kien truc sgdnet hoan chinh

class SGDNet(nn.Module):
    def __init__(self, num_classes=1, input_channels=3, pretrained=True):
        super().__init__()
        f = [64, 64, 128, 256, 512]

        # 1. bo ma hoa resnet-34
        self.encoder = ResNet34Encoder(input_channels, pretrained)

        # 2. nhanh sge (su dung layer1 (x1) 64 ch o 1/4 thay vi stem x0 de toi uu chi phi va bam sat repo goc)
        self.sge = SGE(s4_in=f[4], s1_in=f[1], mid=256, guide_ch=16)

        # 3. nhanh sgdc lam cau noi trung gian tren cac skip connections
        self.sgdc0 = SGDC(dim=f[0], guide_ch=16)
        self.sgdc1 = SGDC(dim=f[1], guide_ch=16)
        self.sgdc2 = SGDC(dim=f[2], guide_ch=16)
        self.sgdc3 = SGDC(dim=f[3], guide_ch=16)
        self.sgdc4 = SGDC(dim=f[4], guide_ch=16)

        # 4. bo giai ma u-net++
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

        self.att = CBAM(f[0])

        self.final = nn.Conv2d(f[0], num_classes, 1)

    def forward(self, x):
        # buoc 1: ma hoa lay dac trung tu cac tang
        x0_0, x1_0, x2_0, x3_0, x4_0 = self.encoder(x)

        # buoc 2: nhanh sge nhan dac trung layer4 (x4_0) va layer1 (x1_0) de trich xuat vien
        edge_map_raw, guidance = self.sge(x4_0, x1_0)

        # buoc 3: dac trung tho di qua khoi sgdc de got giua
        x0_ref = self.sgdc0(x0_0, guidance)
        x1_ref = self.sgdc1(x1_0, guidance)
        x2_ref = self.sgdc2(x2_0, guidance)
        x3_ref = self.sgdc3(x3_0, guidance)
        x4_ref = self.sgdc4(x4_0, guidance)

        # buoc 4: giai ma u-net++
        x0_1 = self.conv0_1(
            torch.cat([x0_ref, F.interpolate(self.r1(x1_ref), x0_ref.shape[2:], mode='bilinear', align_corners=False)],
                      1))
        x1_1 = self.conv1_1(
            torch.cat([x1_ref, F.interpolate(self.r2(x2_ref), x1_ref.shape[2:], mode='bilinear', align_corners=False)],
                      1))
        x2_1 = self.conv2_1(
            torch.cat([x2_ref, F.interpolate(self.r3(x3_ref), x2_ref.shape[2:], mode='bilinear', align_corners=False)],
                      1))
        x3_1 = self.conv3_1(
            torch.cat([x3_ref, F.interpolate(self.r4(x4_ref), x3_ref.shape[2:], mode='bilinear', align_corners=False)],
                      1))

        x0_2 = self.conv0_2(torch.cat(
            [x0_ref, x0_1, F.interpolate(self.r1(x1_1), x0_ref.shape[2:], mode='bilinear', align_corners=False)], 1))
        x1_2 = self.conv1_2(torch.cat(
            [x1_ref, x1_1, F.interpolate(self.r2(x2_1), x1_ref.shape[2:], mode='bilinear', align_corners=False)], 1))
        x2_2 = self.conv2_2(torch.cat(
            [x2_ref, x2_1, F.interpolate(self.r3(x3_1), x2_ref.shape[2:], mode='bilinear', align_corners=False)], 1))

        x0_3 = self.conv0_3(torch.cat(
            [x0_ref, x0_1, x0_2, F.interpolate(self.r1(x1_2), x0_ref.shape[2:], mode='bilinear', align_corners=False)],
            1))
        x1_3 = self.conv1_3(torch.cat(
            [x1_ref, x1_1, x1_2, F.interpolate(self.r2(x2_2), x1_ref.shape[2:], mode='bilinear', align_corners=False)],
            1))

        x0_4 = self.conv0_4(torch.cat([x0_ref, x0_1, x0_2, x0_3,
                                       F.interpolate(self.r1(x1_3), x0_ref.shape[2:], mode='bilinear',
                                                     align_corners=False)], 1))

        # buoc 5: qua cbam va xuat ra mask phan vung va ban do vien
        x_att = self.att(x0_4)
        out = self.final(x_att)
        out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        edge_map = F.interpolate(edge_map_raw, size=x.shape[2:], mode="bilinear", align_corners=False, antialias=True)

        return out, edge_map
