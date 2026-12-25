"""Whole-hand baseline: later used as the cross-check for the per-bone model."""
import torch
from torch import nn
from torchvision import models

# name -> feature channels
BACKBONES = {"efficientnet_b0": 1280, "efficientnet_v2_s": 1280, "convnext_tiny": 768}
AGE_MEAN, AGE_STD = 127.0, 41.0  # months; only rescales the output


class WholeHandNet(nn.Module):
    def __init__(self, pretrained: bool = True, backbone: str = "efficientnet_b0"):
        super().__init__()
        net = models.get_model(backbone, weights="DEFAULT" if pretrained else None)
        dim = BACKBONES[backbone]
        self.features, self.pool = net.features, nn.AdaptiveAvgPool2d(1)
        # Sex matters: the same skeleton means a different age in boys and girls.
        self.sex = nn.Sequential(nn.Linear(1, 32), nn.SiLU())
        self.head = nn.Sequential(nn.LayerNorm(dim + 32), nn.Linear(dim + 32, 256), nn.SiLU(), nn.Dropout(0.2), nn.Linear(256, 1))

    def forward(self, x, male):
        f = self.pool(self.features(x.expand(-1, 3, -1, -1))).flatten(1)
        z = self.head(torch.cat([f, self.sex(male)], 1)).squeeze(1)
        return z * AGE_STD + AGE_MEAN
