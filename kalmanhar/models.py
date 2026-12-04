"""Model construction and training utilities used by the wearable stress study."""
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier

from . import config as cfg
from . import features


class CNN1D(nn.Module):
    """Same architecture as robust_pipeline.Recognizer, split so features can be
    tapped before pooling: trunk -> (B,128,T/4), pool -> (B,128), head."""

    def __init__(self, channels, classes):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(channels, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(),
            nn.Conv1d(128, 128, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 5, padding=2), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(128, classes)
        self.feat_dim = 128

    def forward(self, x):
        return self.head(self.pool(self.trunk(x)).squeeze(-1))


class CNNLSTM(nn.Module):
    """Conv trunk -> LSTM over the time axis -> linear head."""

    def __init__(self, channels, classes, hidden=128, layers=1, dropout=0.3):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv1d(channels, 64, 5, padding=2), nn.ReLU(),
            nn.Conv1d(64, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(128, hidden, num_layers=layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):
        h = self.trunk(x).transpose(1, 2)            # (B, T/4, 128)
        out, _ = self.lstm(h)
        return self.head(self.drop(out[:, -1]))


@torch.no_grad()
def predict(model, X, device, batch_size=4096):
    """Predicted labels for a torch model on (N,T,C) windows."""
    model.eval()
    result = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start:start + batch_size].transpose(0, 2, 1)).to(device)
        result.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(result)


def build_torch(name, channels, classes):
    """Build a registered backbone; the stress notebooks use the ``small_models`` registry."""
    if cfg.SIZE == "small":
        from . import small_models
        return small_models.build_small(name, channels, classes)
    return {"cnn": CNN1D, "cnn_lstm": CNNLSTM}[name](channels, classes)


def auto_batch(n, base=None):
    """Batch size: the configured one, grown so that an epoch has at most ~60 steps on large training sets
    (small networks are launch-overhead bound, so bigger batches on big datasets cut time without hurting accuracy)."""
    base = base or cfg.TRAIN["batch_size"]
    if cfg.SIZE != "small":
        return base
    return int(max(base, 64 * int(np.ceil(n / 60 / 64))))


def to_device(X, device):
    """(N,T,C) numpy windows -> (N,C,T) tensor resident on the device (one transfer per call)."""
    return torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1))).to(device)


def fit_torch(model, data, device, seed, epochs=None, batch_size=None, lr=None, tag="", log_every=5):
    """Train with Adam; keep the epoch with best validation-subject accuracy."""
    epochs = epochs or cfg.TRAIN["epochs"]
    batch_size = batch_size or auto_batch(len(data["train"][0]))
    lr = lr or cfg.TRAIN["lr"]
    X, y = data["train"][0], data["train"][1]
    Xv, yv = data["val"][0], data["val"][1]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    best_acc, best, best_epoch = -1.0, None, 0
    Xg, yg = to_device(X, device), torch.from_numpy(y).long().to(device)
    for epoch in range(epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(len(X))).to(device)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            opt.zero_grad()
            loss_fn(model(Xg[idx]), yg[idx]).backward()
            opt.step()
        acc = float(np.mean(predict(model, Xv, device) == yv))
        improved = acc > best_acc
        if improved:
            best_acc, best_epoch = acc, epoch + 1
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if tag and ((epoch + 1) % log_every == 0 or epoch + 1 == epochs):
            print(f"      {tag:30s} epoch {epoch+1:2d}/{epochs} val_acc={acc:.4f} best={best_acc:.4f}@{best_epoch}", flush=True)
    model.load_state_dict(best)
    model.eval()
    model.best_epoch = best_epoch
    return model, best_acc


def train_fixed(model, X, y, device, seed, epochs, batch_size=None, lr=None):
    """Train for a fixed number of epochs with no model selection (final-fit protocol)."""
    batch_size = batch_size or auto_batch(len(X))
    lr = lr or cfg.TRAIN["lr"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    Xg, yg = to_device(X, device), torch.from_numpy(y).long().to(device)
    for _ in range(epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(len(X))).to(device)
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            opt.zero_grad()
            loss_fn(model(Xg[idx]), yg[idx]).backward()
            opt.step()
    model.eval()
    return model


def fit_rf(X_train, y_train, seed, n_estimators=300, max_depth=None):
    rf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                n_jobs=-1, random_state=seed)
    rf.fit(features.extract(X_train), y_train)
    return rf


def predict_any(model, X, device):
    """Predicted labels for either an sklearn RF or a torch model on (N,T,C)."""
    if isinstance(model, RandomForestClassifier):
        return model.predict(features.extract(X))
    return predict(model, X, device)
