"""Segmentation architectures: Standard U-Net, Attention-ResUNet (ResNet-34), and Attention-SwinUNet (Swin-Tiny)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StandardUNet(nn.Module):
    """From-scratch CNN U-Net baseline with bilinear upsampling."""

    def __init__(self, in_ch: int = 3, out_ch: int = 1, base_ch: int = 32):
        super().__init__()
        c = base_ch
        self.enc1 = DoubleConv(in_ch, c)
        self.enc2 = DoubleConv(c, c * 2)
        self.enc3 = DoubleConv(c * 2, c * 4)
        self.enc4 = DoubleConv(c * 4, c * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c * 8, c * 16, dropout_p=0.15)
        self.dec4 = DoubleConv(c * 16 + c * 8, c * 8)
        self.dec3 = DoubleConv(c * 8 + c * 4, c * 4)
        self.dec2 = DoubleConv(c * 4 + c * 2, c * 2)
        self.dec1 = DoubleConv(c * 2 + c, c)
        self.head = nn.Conv2d(c, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([F.interpolate(b, size=e4.shape[2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=False), e1], dim=1))
        out = self.head(d1)
        return (out, None) if return_aux else out

    def enable_mc_dropout(self):
        """Enables ONLY Dropout2d layers while freezing BatchNorm statistics."""
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()


class AttentionGate(nn.Module):
    """Additive Attention Gate (Oktay et al., MIDL 2018)."""

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(f_g, f_int, kernel_size=1, bias=False), nn.BatchNorm2d(f_int))
        self.W_x = nn.Sequential(nn.Conv2d(f_l, f_int, kernel_size=1, bias=False), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, kernel_size=1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
        self.last_alpha = None

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(self.relu(self.W_g(g) + self.W_x(x)))
        self.last_alpha = alpha.detach()
        return x * alpha


class AttnResUNet(nn.Module):
    """Pretrained ResNet-34 + Attention Gates + MC Dropout + Deep Supervision + UniMatch Feature Perturbation."""

    def __init__(self, out_ch: int = 1, dropout_p: float = 0.15, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet34(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.enc1 = backbone.layer1
        self.enc2 = backbone.layer2
        self.enc3 = backbone.layer3
        self.enc4 = backbone.layer4
        self.bot_drop = nn.Dropout2d(p=dropout_p)

        self.att4 = AttentionGate(512, 256, 128)
        self.dec4 = DoubleConv(512 + 256, 256, dropout_p=dropout_p)
        self.att3 = AttentionGate(256, 128, 64)
        self.dec3 = DoubleConv(256 + 128, 128, dropout_p=dropout_p)
        self.att2 = AttentionGate(128, 64, 32)
        self.dec2 = DoubleConv(128 + 64, 64, dropout_p=dropout_p)
        self.att1 = AttentionGate(64, 64, 32)
        self.dec1 = DoubleConv(64 + 64, 48, dropout_p=dropout_p * 0.5)

        self.final_conv = DoubleConv(48, 32, dropout_p=0.0)
        self.head = nn.Conv2d(32, out_ch, kernel_size=1)
        self.aux_head = nn.Conv2d(64, out_ch, kernel_size=1)

    def encode(self, x: torch.Tensor):
        s0 = self.stem(x)
        e1 = self.enc1(self.maxpool(s0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.bot_drop(self.enc4(e3))
        return s0, e1, e2, e3, e4

    def decode(self, feats, out_size, return_aux: bool = False):
        s0, e1, e2, e3, e4 = feats
        g4 = F.interpolate(e4, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([g4, self.att4(g4, e3)], dim=1))
        g3 = F.interpolate(d4, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([g3, self.att3(g3, e2)], dim=1))
        g2 = F.interpolate(d3, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([g2, self.att2(g2, e1)], dim=1))
        g1 = F.interpolate(d2, size=s0.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([g1, self.att1(g1, s0)], dim=1))
        logits = self.head(self.final_conv(F.interpolate(d1, size=out_size, mode="bilinear", align_corners=False)))
        if return_aux:
            aux_logits = F.interpolate(self.aux_head(d2), size=out_size, mode="bilinear", align_corners=False)
            return logits, aux_logits
        return logits

    def forward(self, x: torch.Tensor, return_aux: bool = False, fp_drop_p: float = 0.0):
        s0, e1, e2, e3, e4 = self.encode(x)
        if fp_drop_p > 0.0:
            e1 = F.dropout2d(e1, p=fp_drop_p * 0.4, training=True)
            e2 = F.dropout2d(e2, p=fp_drop_p * 0.6, training=True)
            e3 = F.dropout2d(e3, p=fp_drop_p * 0.8, training=True)
            e4 = F.dropout2d(e4, p=fp_drop_p, training=True)
        return self.decode((s0, e1, e2, e3, e4), x.shape[2:], return_aux=return_aux)

    def enable_mc_dropout(self):
        """Enables ONLY Dropout2d layers while freezing BatchNorm statistics."""
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

    def get_encoder_decoder_params(self):
        enc = (
            list(self.stem.parameters())
            + list(self.enc1.parameters())
            + list(self.enc2.parameters())
            + list(self.enc3.parameters())
            + list(self.enc4.parameters())
        )
        enc_ids = set(id(p) for p in enc)
        return enc, [p for p in self.parameters() if id(p) not in enc_ids]


class AttnSwinUNet(nn.Module):
    """Hierarchical Vision Transformer Segmentation Network:
    Pretrained Swin-Tiny (Liu et al., ICCV 2021) + High-Res Conv Stem + Attention Gates + MC Dropout + UniMatch FP.
    """

    def __init__(self, out_ch: int = 1, dropout_p: float = 0.15, pretrained: bool = True):
        super().__init__()
        weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.swin_t(weights=weights)

        self.swin_s1 = nn.Sequential(backbone.features[0], backbone.features[1])  # (96,  64x64)
        self.swin_s2 = nn.Sequential(backbone.features[2], backbone.features[3])  # (192, 32x32)
        self.swin_s3 = nn.Sequential(backbone.features[4], backbone.features[5])  # (384, 16x16)
        self.swin_s4 = nn.Sequential(backbone.features[6], backbone.features[7])  # (768, 8x8)
        self.swin_norm = backbone.norm

        self.hr_stem = nn.Sequential(
            nn.Conv2d(3, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            DoubleConv(48, 48, dropout_p=0.0),
        )
        self.bot_proj = nn.Sequential(
            nn.Conv2d(768, 384, kernel_size=1, bias=False),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
        )

        self.att4 = AttentionGate(384, 384, 128)
        self.dec4 = DoubleConv(384 + 384, 256, dropout_p=dropout_p)
        self.att3 = AttentionGate(256, 192, 96)
        self.dec3 = DoubleConv(256 + 192, 128, dropout_p=dropout_p)
        self.att2 = AttentionGate(128, 96, 48)
        self.dec2 = DoubleConv(128 + 96, 64, dropout_p=dropout_p)
        self.att1 = AttentionGate(64, 48, 32)
        self.dec1 = DoubleConv(64 + 48, 48, dropout_p=dropout_p * 0.5)

        self.final_conv = DoubleConv(48, 32, dropout_p=0.0)
        self.head = nn.Conv2d(32, out_ch, kernel_size=1)
        self.aux_head = nn.Conv2d(64, out_ch, kernel_size=1)

    def encode(self, x: torch.Tensor):
        s0 = self.hr_stem(x)
        h1 = self.swin_s1(x)
        h2 = self.swin_s2(h1)
        h3 = self.swin_s3(h2)
        h4 = self.swin_norm(self.swin_s4(h3))
        e1 = h1.permute(0, 3, 1, 2).contiguous()
        e2 = h2.permute(0, 3, 1, 2).contiguous()
        e3 = h3.permute(0, 3, 1, 2).contiguous()
        e4 = self.bot_proj(h4.permute(0, 3, 1, 2).contiguous())
        return s0, e1, e2, e3, e4

    def decode(self, feats, out_size, return_aux: bool = False):
        s0, e1, e2, e3, e4 = feats
        g4 = F.interpolate(e4, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([g4, self.att4(g4, e3)], dim=1))
        g3 = F.interpolate(d4, size=e2.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([g3, self.att3(g3, e2)], dim=1))
        g2 = F.interpolate(d3, size=e1.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([g2, self.att2(g2, e1)], dim=1))
        g1 = F.interpolate(d2, size=s0.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([g1, self.att1(g1, s0)], dim=1))
        logits = self.head(self.final_conv(F.interpolate(d1, size=out_size, mode="bilinear", align_corners=False)))
        if return_aux:
            aux_logits = F.interpolate(self.aux_head(d2), size=out_size, mode="bilinear", align_corners=False)
            return logits, aux_logits
        return logits

    def forward(self, x: torch.Tensor, return_aux: bool = False, fp_drop_p: float = 0.0):
        s0, e1, e2, e3, e4 = self.encode(x)
        if fp_drop_p > 0.0:
            e1 = F.dropout2d(e1, p=fp_drop_p * 0.4, training=True)
            e2 = F.dropout2d(e2, p=fp_drop_p * 0.6, training=True)
            e3 = F.dropout2d(e3, p=fp_drop_p * 0.8, training=True)
            e4 = F.dropout2d(e4, p=fp_drop_p, training=True)
        return self.decode((s0, e1, e2, e3, e4), x.shape[2:], return_aux=return_aux)

    def enable_mc_dropout(self):
        """Enables ONLY Dropout2d layers while freezing BatchNorm/LayerNorm statistics."""
        self.eval()
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

    def get_encoder_decoder_params(self):
        enc = (
            list(self.swin_s1.parameters())
            + list(self.swin_s2.parameters())
            + list(self.swin_s3.parameters())
            + list(self.swin_s4.parameters())
            + list(self.swin_norm.parameters())
        )
        enc_ids = set(id(p) for p in enc)
        return enc, [p for p in self.parameters() if id(p) not in enc_ids]
