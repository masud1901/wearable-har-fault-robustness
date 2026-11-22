"""Kalman filtering of CNN features (the project's original variant).

Pre-pool : filter the (128 ch x 32 steps) feature map along time inside a window.
Post-pool: filter the pooled 128-d vector across consecutive windows of a subject
           stream (reset only at subject boundaries, never on labels).

Scale-free formulation: measurement noise R is expressed relative to the feature
scale, so the gain depends only on Q/R. fixed:    R = 1 (constant), Q = q.
adaptive: R = alpha * rough^2 / ref, where rough is the window's own mean absolute
first difference along time (a blind noise proxy) and ref is the clean-train mean of
rough^2 (a buffer set from clean training data only). Q = q.
"""
import numpy as np
import torch
from torch import nn

from .models import CNN1D


def kalman_time(z, Q, R):
    """Random-walk Kalman along time. z (B,C,T); Q (1,C,1)/scalar; R (B,C,1)/scalar."""
    B, C, T = z.shape
    R = R.expand(B, C, 1) if torch.is_tensor(R) else torch.full((B, C, 1), float(R), device=z.device)
    x = z[:, :, 0]
    P = R[:, :, 0]
    outs = [x]
    for t in range(1, T):
        Pp = P + Q[:, :, 0]
        K = Pp / (Pp + R[:, :, 0])
        x = x + K * (z[:, :, t] - x)
        P = (1 - K) * Pp
        outs.append(x)
    return torch.stack(outs, dim=2)


def kalman_seq(h, Q, R):
    """Random-walk Kalman across a sequence. h (B,L,C); Q (C,)/scalar; R (B,L,C)."""
    B, L, C = h.shape
    x = h[:, 0]
    P = R[:, 0]
    outs = [x]
    for t in range(1, L):
        Pp = P + Q
        K = Pp / (Pp + R[:, t])
        x = x + K * (h[:, t] - x)
        P = (1 - K) * Pp
        outs.append(x)
    return torch.stack(outs, dim=1)


def roughness_sq(z):
    """Per-window, per-channel squared mean |first difference| over time. z (B,C,T)."""
    return (z[:, :, 1:] - z[:, :, :-1]).abs().mean(2).square()


class KFCNN(nn.Module):
    """1D-CNN with an optional Kalman stage. place in {'none','pre','post'},
    mode in {'fixed','adaptive'}."""

    def __init__(self, channels, classes, place="none", mode="fixed", learn=True, q=0.3, alpha=1.0):
        super().__init__()
        self.cnn = CNN1D(channels, classes)
        self.place, self.mode = place, mode
        self.log_q = nn.Parameter(torch.full((128,), float(np.log(q))), requires_grad=learn)
        self.log_alpha = nn.Parameter(torch.full((128,), float(np.log(alpha))), requires_grad=learn)
        self.register_buffer("ref", torch.ones(128))

    def set_scalars(self, q, alpha):
        self.log_q.data.fill_(float(np.log(q)))
        self.log_alpha.data.fill_(float(np.log(alpha)))

    def _R(self, rough):               # rough: (...,C) squared roughness
        if self.mode == "fixed":
            return torch.ones_like(rough)
        return self.log_alpha.exp() * rough / (self.ref + 1e-8)

    def update_ref(self, z, momentum=0.05):
        r = roughness_sq(z).mean(0).detach()
        self.ref.mul_(1 - momentum).add_(momentum * r)

    @torch.no_grad()
    def fit_ref(self, X, device, batch=512):
        """Set the roughness reference from clean TRAINING windows only."""
        self.eval()
        acc = []
        for s in range(0, len(X), batch):
            xb = torch.from_numpy(X[s:s + batch].transpose(0, 2, 1)).to(device)
            acc.append(roughness_sq(self.cnn.trunk(xb)).sum(0))
        self.ref.copy_(torch.stack(acc).sum(0) / len(X))

    def forward(self, x):                                  # window-level: none / pre
        z = self.cnn.trunk(x)
        if self.training and self.mode == "adaptive":
            self.update_ref(z)
        if self.place == "pre":
            rough = roughness_sq(z)                        # (B,C)
            R = self._R(rough).unsqueeze(-1)
            z = kalman_time(z, self.log_q.exp().view(1, -1, 1), R)
        return self.cnn.head(self.cnn.pool(z).squeeze(-1))

    def forward_seq(self, x):                              # post: x (B,L,Cin,T)
        B, L = x.shape[:2]
        z = self.cnn.trunk(x.flatten(0, 1))
        if self.training and self.mode == "adaptive":
            self.update_ref(z)
        rough = roughness_sq(z).view(B, L, -1)
        h = self.cnn.pool(z).squeeze(-1).view(B, L, -1)
        hf = kalman_seq(h, self.log_q.exp(), self._R(rough))
        return self.cnn.head(hf)


@torch.no_grad()
def predict_windows(model, X, device, batch=1024):
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(X[s:s + batch].transpose(0, 2, 1)).to(device)
        out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict_stream(model, X, subject, device):
    """Run the cross-window filter over each subject's full stream (reset only at
    subject boundaries; labels never used)."""
    model.eval()
    pred = np.empty(len(X), dtype=np.int64)
    for s in np.unique(subject):
        idx = np.flatnonzero(subject == s)
        xb = torch.from_numpy(X[idx].transpose(0, 2, 1)).to(device).unsqueeze(0)
        pred[idx] = model.forward_seq(xb).argmax(-1).squeeze(0).cpu().numpy()
    return pred


def predict(model, X, subject, device):
    return predict_stream(model, X, subject, device) if model.place == "post" \
        else predict_windows(model, X, device)


def fit_kf(model, data, device, seed, epochs=30, batch_size=64, lr=1e-3, seq_len=16, tag="",
           augment=None, transform=None, val_extra=None, log_every=5):
    """End-to-end training; best epoch by validation-subject accuracy.

    Default: clean training data. Optional hooks for noise-aware training:
      augment(rng)  -> corrupted copy of the training windows, drawn afresh each epoch
      transform(X)  -> applied to training and validation windows (e.g. a preprocessing step)
      val_extra     -> corrupted validation windows; selection score = mean(clean, corrupted) accuracy
    """
    X, y, subj = data["train"]
    Xv, yv, sv = data["val"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    ce = nn.CrossEntropyLoss()
    best_acc, best = -1.0, None
    Xv_t = transform(Xv) if transform else Xv
    Xe_val = transform(val_extra) if (transform and val_extra is not None) else val_extra
    for epoch in range(epochs):
        model.train()
        losses = []
        Xe = X if augment is None else augment(rng)
        if transform:
            Xe = transform(Xe)
        if model.place == "post":
            starts = []                                   # contiguous chunks inside one subject
            for s in np.unique(subj):
                idx = np.flatnonzero(subj == s)
                off = int(rng.integers(0, seq_len))
                starts += [idx[i:i + seq_len] for i in range(off, len(idx) - seq_len + 1, seq_len)]
            order = rng.permutation(len(starts))
            bs = max(1, batch_size // seq_len)
            for b in range(0, len(order), bs):
                chunk = np.stack([starts[i] for i in order[b:b + bs]])          # (B,L)
                xb = torch.from_numpy(Xe[chunk].transpose(0, 1, 3, 2)).to(device)  # (B,L,C,T)
                yb = torch.from_numpy(y[chunk]).long().to(device)
                opt.zero_grad()
                loss = ce(model.forward_seq(xb).flatten(0, 1), yb.flatten())
                loss.backward()
                opt.step()
                losses.append(loss.item())
        else:
            order = rng.permutation(len(X))
            for b in range(0, len(order), batch_size):
                idx = order[b:b + batch_size]
                xb = torch.from_numpy(Xe[idx].transpose(0, 2, 1)).to(device)
                yb = torch.from_numpy(y[idx]).long().to(device)
                opt.zero_grad()
                loss = ce(model(xb), yb)
                loss.backward()
                opt.step()
                losses.append(loss.item())
        acc = float(np.mean(predict(model, Xv_t, sv, device) == yv))
        if Xe_val is not None:
            acc = 0.5 * (acc + float(np.mean(predict(model, Xe_val, sv, device) == yv)))
        mark = ""
        if acc > best_acc:
            best_acc, mark = acc, " *best"
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        kal = (f" q={model.log_q.detach().exp().mean():.3f} alpha={model.log_alpha.detach().exp().mean():.3f}"
               if model.place != "none" else "")
        if (epoch + 1) % log_every == 0 or epoch + 1 == epochs or epoch == 0:
            print(f"      {tag:22s} epoch {epoch+1:2d}/{epochs} loss={np.mean(losses):.4f} val_acc={acc:.4f} best={best_acc:.4f}{kal}", flush=True)
    model.load_state_dict(best)
    model.eval()
    return model, best_acc
