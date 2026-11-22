"""Small neural recognisers (about 15-50K parameters) with the same tap points as the full models.

Every backbone exposes
    trunk(x)  : (B, C, T) -> (B, F, T')   feature map (Kalman "pre-pool" tap)
    pool(z)   : (B, F, T') -> (B, F, 1)   pooled embedding (Kalman "post-pool" tap)
    head(v)   : (B, F)     -> (B, K)      linear classifier
    feat_dim  = F
so ``kalman_layers.KFCNN`` works unchanged on all of them.

  cnn       depthwise-separable 1D-CNN with global average pooling
  cnn_lstm  the same conv stem followed by one LSTM layer (last state)
  transformer  the same conv stem followed by one self-attention block (mean over time)
"""
import math

import torch
from torch import nn


def _ds(cin, cout, k=5):
    """Depthwise-separable conv block (depthwise k, pointwise 1) + BN + ReLU."""
    return nn.Sequential(nn.Conv1d(cin, cin, k, padding=k // 2, groups=cin, bias=False),
                         nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout), nn.ReLU())


def _stem(channels, w):
    """C -> 2w channels, time reduced 4x by two max-pools."""
    return nn.Sequential(
        nn.Conv1d(channels, w, 5, padding=2, bias=False), nn.BatchNorm1d(w), nn.ReLU(),
        _ds(w, w), nn.MaxPool1d(2),
        _ds(w, 2 * w), nn.MaxPool1d(2))


class _Base(nn.Module):
    feat_dim = 0

    def forward(self, x):
        return self.head(self.pool(self.trunk(x)).squeeze(-1))


class SmallCNN(_Base):
    def __init__(self, channels, classes, w=48):
        super().__init__()
        self.feat_dim = 2 * w
        self.trunk = nn.Sequential(_stem(channels, w), _ds(2 * w, 2 * w))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(2 * w, classes)


class _LastLSTM(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.lstm = nn.LSTM(f, f, batch_first=True)

    def forward(self, z):                       # (B, F, T') -> (B, F, 1)
        out, _ = self.lstm(z.transpose(1, 2))
        return out[:, -1].unsqueeze(-1)


class SmallCNNLSTM(_Base):
    def __init__(self, channels, classes, w=24):
        super().__init__()
        self.feat_dim = 2 * w
        self.trunk = _stem(channels, w)
        self.pool = _LastLSTM(2 * w)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * w, classes))


class _AttnPool(nn.Module):
    def __init__(self, f, heads=2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(f, heads, dim_feedforward=2 * f, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)

    @staticmethod
    def _pos(t, f, device):
        pos = torch.arange(t, device=device).unsqueeze(1)
        div = torch.exp(torch.arange(0, f, 2, device=device) * (-math.log(10000.0) / f))
        pe = torch.zeros(t, f, device=device)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)[:, : f // 2]
        return pe

    def forward(self, z):                       # (B, F, T') -> (B, F, 1)
        h = z.transpose(1, 2)
        h = h + self._pos(h.shape[1], h.shape[2], h.device)
        return self.enc(h).mean(1).unsqueeze(-1)


class TinyTransformer(_Base):
    def __init__(self, channels, classes, w=24):
        super().__init__()
        self.feat_dim = 2 * w
        self.trunk = _stem(channels, w)
        self.pool = _AttnPool(2 * w)
        self.head = nn.Linear(2 * w, classes)


SMALL = {"cnn": SmallCNN, "cnn_lstm": SmallCNNLSTM, "transformer": TinyTransformer}


def build_small(name, channels, classes):
    return SMALL[name](channels, classes)


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_macs(model, channels, window):
    """Multiply-accumulates for one window, counted with forward hooks on conv/linear/LSTM layers."""
    macs = [0]

    def conv_hook(m, i, o):
        macs[0] += int(o.numel() // o.shape[0] * m.in_channels // m.groups * m.kernel_size[0])

    def lin_hook(m, i, o):
        macs[0] += int(m.in_features * m.out_features * (o.numel() // (o.shape[-1] * o.shape[0]) if o.dim() > 2 else 1))

    def lstm_hook(m, i, o):
        t = i[0].shape[1]
        macs[0] += int(t * 4 * m.hidden_size * (m.input_size + m.hidden_size))

    def attn_hook(m, i, o):
        t, f = i[0].shape[2], i[0].shape[1]
        macs[0] += int(t * 4 * f * f + 2 * t * t * f)          # q/k/v/out projections + attention scores/values

    hooks = []
    for mod in model.modules():
        if isinstance(mod, _AttnPool):
            hooks.append(mod.register_forward_hook(attn_hook))
        if isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, nn.LSTM):
            hooks.append(mod.register_forward_hook(lstm_hook))
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, channels, window, device=next(model.parameters()).device))
    model.train(was)
    for h in hooks:
        h.remove()
    return macs[0]
