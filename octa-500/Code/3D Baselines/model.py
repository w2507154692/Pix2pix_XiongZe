import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
#IPN
class IPN(nn.Module):
    def __init__(self, in_channels,n_classes,channels=128):
        super(IPN, self).__init__()
        self.in_channels = in_channels
        self.channels=channels
        self.n_classes = n_classes
        self.input = Double3DConv(in_channels,channels)
        self.PLM1 = PLM(4,channels)
        self.PLM2 = PLM(4,channels)
        self.PLM3 = PLM(4,channels)
        self.PLM4 = PLM(2,channels)
        self.output = Double3DConv(channels,n_classes)
    def forward(self, x):
        x = self.input(x)
        x = self.PLM1(x)
        x = self.PLM2(x)
        x = self.PLM3(x)
        x = self.PLM4(x)
        logits = self.output(x)
        return logits
class PLM(nn.Module):

    def __init__(self, poolingsize, channels):
        super().__init__()
        self.unipool=nn.MaxPool3d(kernel_size=[poolingsize, 1, 1])
        self.conv=Double3DConv(channels,channels)
    def forward(self, x):
        x=self.unipool(x)
        x=self.conv(x)
        return x
class Double3DConv(nn.Module):
    """(convolution=> ReLU) * 2"""
    def __init__(self, in_channels,out_channels):
        super().__init__()
        self.double_3dconv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_3dconv(x)

#IPN-V2
class IPNV2(nn.Module):
    def __init__(self, in_channels,n_classes):
        super(IPNV2, self).__init__()
        self.FPM1 = FPM(in_channels,16,h=16)#128->8
        self.FPM2 = FPM(16,32,h=4)#8->2
        self.FPM3 = FPM(32,64,h=2)#2->1
        self.SegNet2D = UNet(64, 128,n_classes)
    def forward(self, x):
        x = self.FPM1(x)
        x = self.FPM2(x)
        x = self.FPM3(x)
        x = torch.squeeze(x, 2)
        x = self.SegNet2D(x)
        logits = torch.unsqueeze(x, 2)
        return logits

class FPM(nn.Module):
    def __init__(self, in_channels,out_channels,h):
        super().__init__()
        self.conv1 =nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(h,1,1), padding=(0,0,0),stride=(h,1,1)),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(h, 3, 3), padding=(0, 1, 1), stride=(h, 1, 1)),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=(h, 3, 3), padding=(0, 2, 2), stride=(h, 1, 1),dilation=(1,2,2)),
            nn.ReLU(inplace=True),
        )
        self.maxpool= nn.MaxPool3d(kernel_size=[h, 1, 1])
        self.conv4 = nn.Sequential(
            nn.Conv3d(out_channels*3+in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        x1=self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4=self.maxpool(x)
        x = torch.cat([x1, x2], dim=1)
        x = torch.cat([x, x3], dim=1)
        x = torch.cat([x, x4], dim=1)
        x = self.conv4(x)
        return x
class UNet(nn.Module):
    def __init__(self, in_channels,channels, n_classes):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.channels=channels
        self.n_classes = n_classes
        self.inc = DoubleConv2D(in_channels, channels)
        self.down1 = Down(channels)
        self.down2 = Down(channels)
        self.down3 = Down(channels)
        self.down4 = Down(channels)
        self.up1 = Up(channels)
        self.up2 = Up(channels)
        self.up3 = Up(channels)
        self.up4 = Up(channels)
        self.outc = DoubleConv2D(channels, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        feature = self.up4(x, x1)
        logits = self.outc(feature)
        return logits
class DoubleConv2D(nn.Module):
    """(convolution=> ReLU) * 2"""
    def __init__(self, in_channels,out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels,  kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)
class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv2D(channels,channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)
class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, channels,  bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(channels // 2, channels // 2, kernel_size=2, stride=2)  #cyr6e# channels ?

        self.conv = DoubleConv2D(channels*2,channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = torch.tensor([x2.size()[2] - x1.size()[2]])
        diffX = torch.tensor([x2.size()[3] - x1.size()[3]])

        x1 = torch.nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

