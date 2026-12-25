"""The classifier head: causal convolutions + GRU over Nearfield features, two sigmoid outputs (near, far)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NIN = 80


class Head(nn.Module):
    def __init__(self, nin=NIN, ch=128, hid=128, layers=2, nout=2):
        super().__init__()
        self.register_buffer("mu", torch.zeros(nin))
        self.register_buffer("sd", torch.ones(nin))
        self.k1, self.k2, self.d2 = 3, 3, 2
        self.c1 = nn.Conv1d(nin, ch, self.k1)
        self.c2 = nn.Conv1d(ch, ch, self.k2, dilation=self.d2)
        self.gru = nn.GRU(ch, hid, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hid, nout)
        self.p1 = self.k1 - 1
        self.p2 = (self.k2 - 1) * self.d2

    def forward(self, x, h=None):
        """x: (B, T, 80) features -> logits (B, T, 2). Causal: frame t sees frames <= t only."""
        x = ((x - self.mu) / self.sd).transpose(1, 2)
        x = F.gelu(self.c1(F.pad(x, (self.p1, 0))))
        x = F.gelu(self.c2(F.pad(x, (self.p2, 0))))
        y, h = self.gru(x.transpose(1, 2), h)
        return self.out(y)

    def step(self, x, s1, s2, h):
        """Streaming form for ONNX: x (1, n, 80), conv histories s1 (1, 80, 2), s2 (1, ch, 4), GRU state h.
        Returns probabilities (1, n, 2) and the new states."""
        x = ((x - self.mu) / self.sd).transpose(1, 2)
        a = torch.cat([s1, x], 2)
        s1n = a[:, :, -self.p1:]
        x = F.gelu(self.c1(a))
        b = torch.cat([s2, x], 2)
        s2n = b[:, :, -self.p2:]
        x = F.gelu(self.c2(b))
        y, hn = self.gru(x.transpose(1, 2), h)
        return torch.sigmoid(self.out(y)), s1n, s2n, hn
