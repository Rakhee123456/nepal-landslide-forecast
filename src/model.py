"""
ConvLSTM landslide forecaster.

  dynamic sequence (T days x [rain, S1 VV, S1 VH]) --> ConvLSTM --> h_T  (memory of the monsoon so far)
  static layers (terrain, soil, forest, road) + 72 h forecast rain --> CNN encoder
  [h_T, static features] --> conv head --> P(landslide in next 72 h) for every grid cell
"""
import math
import torch
import torch.nn as nn


class ConvLSTMCell(nn.Module):
    def __init__(self, in_ch, hid, k=3):
        super().__init__()
        self.hid = hid
        self.conv = nn.Conv2d(in_ch + hid, 4 * hid, k, padding=k // 2)

    def forward(self, x, h, c):
        i, f, o, g = torch.split(self.conv(torch.cat([x, h], 1)), self.hid, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class LandslideNet(nn.Module):
    def __init__(self, dyn_channels=3, static_channels=11, hidden=24, layers=1, prior=0.01):
        super().__init__()
        self.dyn_in = nn.Sequential(nn.Conv2d(dyn_channels, 16, 3, padding=1), nn.ReLU())
        self.cells = nn.ModuleList(
            [ConvLSTMCell(16 if l == 0 else hidden, hidden) for l in range(layers)])
        self.static_enc = nn.Sequential(
            nn.Conv2d(static_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU())
        self.head = nn.Sequential(
            nn.Conv2d(hidden + 32, 32, 3, padding=1), nn.ReLU(), nn.Dropout2d(0.1),
            nn.Conv2d(32, 1, 1))
        nn.init.constant_(self.head[-1].bias, math.log(prior / (1 - prior)))

    def forward(self, dyn, stat):
        B, T, _, H, W = dyn.shape
        hs = [dyn.new_zeros(B, c.hid, H, W) for c in self.cells]
        cs = [dyn.new_zeros(B, c.hid, H, W) for c in self.cells]
        for t in range(T):
            x = self.dyn_in(dyn[:, t])
            for l, cell in enumerate(self.cells):
                hs[l], cs[l] = cell(x, hs[l], cs[l])
                x = hs[l]
        return self.head(torch.cat([hs[-1], self.static_enc(stat)], 1))  # logits (B,1,H,W)


def focal_loss(logits, target, alpha=0.75, gamma=2.0):
    """Focal loss: focuses training on rare, hard landslide cells."""
    p = torch.sigmoid(logits)
    ce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return (a_t * (1 - p_t) ** gamma * ce).mean()
