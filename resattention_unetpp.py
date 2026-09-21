import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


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


class ResNet34Encoder(nn.Module):
    def __init__(self, input_channels=1, pretrained=True):
        super().__init__()
        resnet = models.resnet34(pretrained=pretrained)

        if input_channels != 3:
            w = resnet.conv1.weight
            new = nn.Conv2d(input_channels, 64,
                            kernel_size=7, stride=2, padding=3, bias=False)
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
        x0 = self.conv1(x)
        x1 = self.layer1(self.pool(x0))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x0, x1, x2, x3, x4


class ResAttentionUNetPP(nn.Module):
    def __init__(self, num_classes=1, input_channels=1, pretrained=True):
        super().__init__()

        f = [64, 64, 128, 256, 512]
        self.encoder = ResNet34Encoder(input_channels, pretrained)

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

        self.att = CBAM(f[0])        # ONLY ONE ATTENTION AS FIG.3

        self.final = nn.Conv2d(f[0], num_classes, 1)

    def forward(self, x):
        x0_0, x1_0, x2_0, x3_0, x4_0 = self.encoder(x)

        x0_1 = self.conv0_1(torch.cat([x0_0, F.interpolate(self.r1(x1_0), x0_0.shape[2:], mode='bilinear')], 1))
        x1_1 = self.conv1_1(torch.cat([x1_0, F.interpolate(self.r2(x2_0), x1_0.shape[2:], mode='bilinear')], 1))
        x2_1 = self.conv2_1(torch.cat([x2_0, F.interpolate(self.r3(x3_0), x2_0.shape[2:], mode='bilinear')], 1))
        x3_1 = self.conv3_1(torch.cat([x3_0, F.interpolate(self.r4(x4_0), x3_0.shape[2:], mode='bilinear')], 1))

        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, F.interpolate(self.r1(x1_1), x0_0.shape[2:], mode='bilinear')], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, F.interpolate(self.r2(x2_1), x1_0.shape[2:], mode='bilinear')], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, F.interpolate(self.r3(x3_1), x2_0.shape[2:], mode='bilinear')], 1))

        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2,
                                       F.interpolate(self.r1(x1_2), x0_0.shape[2:], mode='bilinear')], 1))

        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2,
                                       F.interpolate(self.r2(x2_2), x1_0.shape[2:], mode='bilinear')], 1))

        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3,
                                       F.interpolate(self.r1(x1_3), x0_0.shape[2:], mode='bilinear')], 1))

        x_att = self.att(x0_4)

        out = self.final(x_att)
        out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return out
