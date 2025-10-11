"""
生成器模型
使用 Unet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import center_crop


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, down=True, act="relu", use_dropout=False):
        """

        :param in_channels:
        :param out_channels:
        :param down: True代表正常卷积（下采样），False代表转置卷积（上采样）
        :param act:
        :param use_dropout:
        """
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False, padding_mode='reflect')
            if down
            else nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU() if act =='relu' else nn.LeakyReLU()
        )
        self.use_dropout = use_dropout
        self.droupout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.conv(x)
        return self.droupout(x) if self.use_dropout else x

class Generator(nn.Module):
    def __init__(self, in_channels=1, features=64):
        super().__init__()
        self.initial_down = nn.Sequential(
            nn.Conv2d(in_channels, features, 4, 2, 1, padding_mode='reflect'),
            nn.LeakyReLU(0.2),
        )

        self.down1 = Block(features, features * 2, down=True, act='leaky', use_dropout=False)
        self.down2 = Block(features * 2, features * 4, down=True, act='leaky', use_dropout=False)
        self.down3 = Block(features * 4, features * 8, down=True, act='leaky', use_dropout=False)
        self.down4 = Block(features * 8, features * 8, down=True, act='leaky', use_dropout=False)
        self.down5 = Block(features * 8, features * 8, down=True, act='leaky', use_dropout=False)
        self.down6 = Block(features * 8, features * 8, down=True, act='leaky', use_dropout=False)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features * 8, features * 8, 4, 2, 1, padding_mode='reflect'),
            nn.ReLU(),
        )

        self.up1 = Block(features * 8, features * 8, down=False, act='relu', use_dropout=True)
        self.up2 = Block(features * 8 * 2, features * 8, down=False, act='relu', use_dropout=True)
        self.up3 = Block(features * 8 * 2, features * 8, down=False, act='relu', use_dropout=True)
        self.up4 = Block(features * 8 * 2, features * 8, down=False, act='relu', use_dropout=False)
        self.up5 = Block(features * 8 * 2, features * 4, down=False, act='relu', use_dropout=False)
        self.up6 = Block(features * 4 * 2, features * 2, down=False, act='relu', use_dropout=False)
        self.up7 = Block(features * 2 * 2, features, down=False, act='relu', use_dropout=False)
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(features * 2, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x): # x:(1, 640, 400)
        d1 = self.initial_down(x) # d1:(64, 320, 200)
        d2 = self.down1(d1) # d2:(128, 160, 100)
        d3 = self.down2(d2) # d3:(256, 80, 50)
        d4 = self.down3(d3) # d4:(512, 40, 25)
        d5 = self.down4(d4) # d5:(512, 20, 12)
        d6 = self.down5(d5) # d6:(512, 10, 6)
        d7 = self.down6(d6) # d7:(512, 5, 3)
        bottleneck = self.bottleneck(d7) # bottlenect:(512, 2, 1)
        up1 = self.up1(bottleneck) # up1:(512, 4, 2)
        up2 = self.up2(torch.cat([up1, center_crop(d7, up1.shape[2:])], dim=1)) # up2:(512, 8, 4)
        up3 = self.up3(torch.cat([up2, center_crop(d6, up2.shape[2:])], dim=1)) # up3:(512, 16, 8)
        up4 = self.up4(torch.cat([up3, center_crop(d5, up3.shape[2:])], dim=1)) # up4:(512, 32, 16)
        up5 = self.up5(torch.cat([up4, center_crop(d4, up4.shape[2:])], dim=1)) # up5:(256, 64, 32)
        up6 = self.up6(torch.cat([up5, center_crop(d3, up5.shape[2:])], dim=1)) # up6:(128, 128, 64)
        up7 = self.up7(torch.cat([up6, center_crop(d2, up6.shape[2:])], dim=1)) # up7:(64, 256, 128)
        final = self.final_up(torch.cat([up7, center_crop(d1, up7.shape[2:])], dim=1)) # final:(1, 512, 256)
        return F.interpolate(final, (640, 400), mode='bilinear', align_corners=False) # return: (1, 640, 400)

def test():
    x = torch.randn((1, 3, 256, 256))
    model = Generator(in_channels=3, features=64)
    preds = model(x)
    print(preds.shape)

if __name__ == '__main__':
    test()