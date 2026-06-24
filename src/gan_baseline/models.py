"""
GANomaly 网络 (Akcay et al. 2018)。
生成器 = Encoder1 (GE) -> Decoder (Gd) -> Encoder2 (E)
  - x  --Gd(Ge(x))--> x_hat (重建)
  - z  = Ge(x), z_hat = E(x_hat)
异常分 = ||z - z_hat||  (隐向量重建误差)
判别器 D = DCGAN 判别器,取中间特征做 feature matching 对抗损失。
为 64x64 输入设计。
"""
import torch
import torch.nn as nn
import config as C


class Encoder(nn.Module):
    """64x64x3 -> nz 向量。"""
    def __init__(self, nc=C.N_CHANNELS, nz=C.NZ, ndf=C.NDF):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),         # 32
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False),      # 16
            nn.BatchNorm2d(ndf*2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False),    # 8
            nn.BatchNorm2d(ndf*4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*4, ndf*8, 4, 2, 1, bias=False),    # 4
            nn.BatchNorm2d(ndf*8), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*8, nz, 4, 1, 0, bias=False),       # 1
        )

    def forward(self, x):
        return self.main(x)


class Decoder(nn.Module):
    """nz 向量 -> 64x64x3。"""
    def __init__(self, nc=C.N_CHANNELS, nz=C.NZ, ngf=C.NGF):
        super().__init__()
        self.main = nn.Sequential(
            nn.ConvTranspose2d(nz, ngf*8, 4, 1, 0, bias=False),   # 4
            nn.BatchNorm2d(ngf*8), nn.ReLU(True),
            nn.ConvTranspose2d(ngf*8, ngf*4, 4, 2, 1, bias=False),# 8
            nn.BatchNorm2d(ngf*4), nn.ReLU(True),
            nn.ConvTranspose2d(ngf*4, ngf*2, 4, 2, 1, bias=False),# 16
            nn.BatchNorm2d(ngf*2), nn.ReLU(True),
            nn.ConvTranspose2d(ngf*2, ngf, 4, 2, 1, bias=False),  # 32
            nn.BatchNorm2d(ngf), nn.ReLU(True),
            nn.ConvTranspose2d(ngf, nc, 4, 2, 1, bias=False),     # 64
            nn.Tanh(),
        )

    def forward(self, z):
        return self.main(z)


class NetG(nn.Module):
    """生成器: Ge -> Gd -> E。返回 (x_hat, z, z_hat)。"""
    def __init__(self):
        super().__init__()
        self.ge = Encoder()
        self.gd = Decoder()
        self.e  = Encoder()

    def forward(self, x):
        z = self.ge(x)
        x_hat = self.gd(z)
        z_hat = self.e(x_hat)
        return x_hat, z, z_hat


class NetD(nn.Module):
    """判别器,返回 (分类输出, 中间特征) 用于 feature matching。"""
    def __init__(self, nc=C.N_CHANNELS, ndf=C.NDF):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf*2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*2, ndf*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf*4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf*4, ndf*8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf*8), nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(ndf*8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        feat = self.features(x)
        out = self.classifier(feat).view(-1)
        return out, feat


def weights_init(m):
    cn = m.__class__.__name__
    if "Conv" in cn:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in cn:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
