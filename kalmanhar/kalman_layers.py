"""Kalman filtering of CNN features (the project's original variant).

Pre-pool : filter the (feat_dim channels x T/4 steps) feature map along time inside a window
           (96 channels and 32 steps for the default small CNN on 128-sample windows; 128 channels
           for the full CNN).
Post-pool: filter the pooled feat_dim-d vector across consecutive windows of a subject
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

from . import models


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

    def __init__(self, channels, classes, place="none", mode="fixed", learn=True, q=0.3, alpha=1.0, backbone="cnn"):
        super().__init__()
        self.cnn = models.build_torch(backbone, channels, classes)
        F = self.cnn.feat_dim
        self.place, self.mode = place, mode
        self.log_q = nn.Parameter(torch.full((F,), float(np.log(q))), requires_grad=learn)
        self.log_alpha = nn.Parameter(torch.full((F,), float(np.log(alpha))), requires_grad=learn)
        self.register_buffer("ref", torch.ones(F))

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
        return self.seq_head(h, rough)

    def seq_head(self, h, rough):                          # h, rough: (B,L,F) pooled embeddings / roughness
        return self.cnn.head(kalman_seq(h, self.log_q.exp(), self._R(rough)))


@torch.no_grad()
def predict_windows(model, X, device, batch=1024):
    model.eval()
    out = []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(X[s:s + batch].transpose(0, 2, 1)).to(device)
        out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict_stream(model, X, subject, device, chunk=2048):
    """Run the cross-window filter over each subject's full stream (reset only at subject boundaries;
    labels never used). Embeddings are computed in large batches and all subjects are filtered together
    (zero-padded at the end, which cannot affect earlier outputs because the filter is causal)."""
    model.eval()
    H, R = [], []
    for s0 in range(0, len(X), chunk):
        z = model.cnn.trunk(models.to_device(X[s0:s0 + chunk], device))
        R.append(roughness_sq(z))
        H.append(model.cnn.pool(z).squeeze(-1))
    H, R = torch.cat(H), torch.cat(R)
    groups = [np.flatnonzero(subject == s) for s in np.unique(subject)]
    Lmax = max(len(g) for g in groups)
    Hp = torch.zeros(len(groups), Lmax, H.shape[1], device=device)
    Rp = torch.ones_like(Hp)
    for k, g in enumerate(groups):
        gi = torch.from_numpy(g).to(device)
        Hp[k, :len(g)], Rp[k, :len(g)] = H[gi], R[gi]
    out = model.seq_head(Hp, Rp).argmax(-1).cpu().numpy()
    pred = np.empty(len(X), dtype=np.int64)
    for k, g in enumerate(groups):
        pred[g] = out[k, :len(g)]
    return pred


def predict(model, X, subject, device):
    return predict_stream(model, X, subject, device) if model.place == "post" \
        else predict_windows(model, X, device)


def fit_kf(model, data, device, seed, epochs=None, batch_size=None, lr=None, seq_len=16, tag="",
           augment=None, transform=None, val_extra=None, log_every=5, weight_decay=0.0):
    """End-to-end training; best epoch by validation-subject accuracy.

    Default: clean training data. Optional hooks for noise-aware training:
      augment(rng)  -> corrupted copy of the training windows, drawn afresh each epoch
      transform(X)  -> applied to training and validation windows (e.g. a preprocessing step)
      val_extra     -> corrupted validation windows; selection score = mean(clean, corrupted) accuracy
    """
    from . import config as cfg
    epochs = epochs or cfg.TRAIN["epochs"]
    batch_size = batch_size or models.auto_batch(len(data["train"][0]))
    lr = lr or cfg.TRAIN["lr"]
    X, y, subj = data["train"]
    Xv, yv, sv = data["val"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model.to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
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
        Xg, yg = models.to_device(Xe, device), torch.from_numpy(y).long().to(device)
        if model.place == "post":
            starts = []                                   # contiguous chunks inside one subject
            for s in np.unique(subj):
                idx = np.flatnonzero(subj == s)
                off = int(rng.integers(0, seq_len))
                starts += [idx[i:i + seq_len] for i in range(off, len(idx) - seq_len + 1, seq_len)]
            order = rng.permutation(len(starts))
            bs = max(32, batch_size // seq_len)          # the filter loop is sequential: more sequences per step is cheaper
            for b in range(0, len(order), bs):
                chunk = np.stack([starts[i] for i in order[b:b + bs]])          # (B,L)
                ci = torch.from_numpy(chunk).to(device)
                xb, yb = Xg[ci], yg[ci]                                          # (B,L,C,T), (B,L)
                opt.zero_grad()
                loss = ce(model.forward_seq(xb).flatten(0, 1), yb.flatten())
                loss.backward()
                opt.step()
                losses.append(loss.item())
        else:
            order = rng.permutation(len(X))
            for b in range(0, len(order), batch_size):
                idx = torch.from_numpy(order[b:b + batch_size]).to(device)
                opt.zero_grad()
                loss = ce(model(Xg[idx]), yg[idx])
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
