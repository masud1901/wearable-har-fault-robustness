"""Learned denoiser baseline: a small residual 1D-CNN trained to map corrupted windows to clean ones.

It sees the same corruption sampler as the augmented classifiers (optionally without one type), and
is trained with an MSE loss on the training subjects only; the best epoch is chosen by validation MSE.
"""
import numpy as np
import torch
from torch import nn


class Denoiser(nn.Module):
    def __init__(self, channels, width=32, k=7):
        super().__init__()
        pad = k // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, width, k, padding=pad), nn.GELU(),
            nn.Conv1d(width, width, k, padding=2 * pad, dilation=2), nn.GELU(),
            nn.Conv1d(width, width, k, padding=4 * pad, dilation=4), nn.GELU(),
            nn.Conv1d(width, channels, k, padding=pad))

    def forward(self, x):                                   # (B, C, T) -> (B, C, T), residual
        return x + self.net(x)


def fit_denoiser(X, augment, Xv, augment_val, device, seed, epochs=15, batch=256, lr=1e-3, tag="dae"):
    """X: clean training windows (N,T,C); augment(rng) -> corrupted copy of X. Same for validation."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 2000)
    model = Denoiser(X.shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    clean = torch.from_numpy(X.transpose(0, 2, 1).copy()).to(device)
    vclean = torch.from_numpy(Xv.transpose(0, 2, 1).copy()).to(device)
    vnoisy = torch.from_numpy(augment_val(np.random.default_rng(seed + 3000)).transpose(0, 2, 1).copy()).to(device)
    best, best_state = np.inf, None
    for ep in range(epochs):
        model.train()
        noisy = torch.from_numpy(augment(rng).transpose(0, 2, 1).copy()).to(device)
        order = torch.from_numpy(rng.permutation(len(X))).to(device)
        for b in range(0, len(X), batch):
            idx = order[b:b + batch]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(noisy[idx]), clean[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(np.mean([nn.functional.mse_loss(model(vnoisy[s:s + 1024]), vclean[s:s + 1024]).item()
                               for s in range(0, len(vclean), 1024)]))
        if v < best:
            best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
        if ep == 0 or (ep + 1) % 5 == 0:
            print(f"      {tag:22s} epoch {ep+1:2d}/{epochs} val_mse={v:.4f} best={best:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    return model, best


@torch.no_grad()
def apply(model, X, device, batch=2048):
    out = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(X[s:s + batch].transpose(0, 2, 1).copy()).to(device)
        out.append(model(xb).cpu().numpy().transpose(0, 2, 1))
    return np.concatenate(out).astype(np.float32)
