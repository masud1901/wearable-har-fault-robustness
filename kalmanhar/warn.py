"""Label free breakdown warning scores for a classifier on a batch of unlabeled windows.

A *batch* is a set of test windows (here: all windows of one subject under one condition). Every score is
computed from the batch's logits and penultimate embeddings only; higher always means "more likely broken".

  msp     1 - mean maximum softmax probability                          (Hendrycks & Gimpel 2017)
  atc     1 - fraction of windows above the confidence threshold that   (Garg et al. 2022, ATC)
          reproduces the accuracy of clean validation data
  mahal   mean over windows of the smallest Mahalanobis distance of the  (Lee et al. 2018)
          embedding to a class mean (tied, shrunk covariance of the training embeddings)
  frechet Frechet distance between the batch embedding Gaussian and the  (Deng & Zheng 2021 style, zero shot)
          clean validation one, in a PCA space fitted on training embeddings
  oracle  1 - mean cosine similarity of each window's embedding to the embedding of its clean copy (NOT deployable:
          needs the clean window; kept as an upper bound)

Alarm threshold of every score: the 95th percentile of that score over bootstrap batches of clean validation
windows (`calibrate`). No fault data and no labels of test windows are ever used.
"""
import numpy as np
import torch
from scipy.linalg import sqrtm

PCA_DIM = 32
SCORES = ("msp", "atc", "mahal", "frechet")          # deployable; "oracle" is added when clean copies exist


@torch.no_grad()
def embed_logits(model, X, device, batch=1024):
    """(N,T,C) windows -> penultimate embeddings (N,F) and logits (N,K); model is a KFCNN with place 'none'."""
    model.eval()
    es, ls = [], []
    for s in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[s:s + batch].transpose(0, 2, 1))).to(device)
        e = model.cnn.pool(model.cnn.trunk(xb)).squeeze(-1)
        es.append(e.float().cpu().numpy())
        ls.append(model.cnn.head(e).float().cpu().numpy())
    return np.concatenate(es), np.concatenate(ls)


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


class Reference:
    """Statistics of the clean training and validation data that the scores are measured against."""

    def __init__(self, E_train, y_train, E_val, logits_val, y_val, shrink=1e-2):
        K = int(max(y_train.max(), y_val.max())) + 1
        d = E_train.shape[1]
        self.means = np.stack([E_train[y_train == k].mean(0) if (y_train == k).any() else E_train.mean(0)
                               for k in range(K)])
        centred = E_train - self.means[y_train]
        cov = centred.T @ centred / max(1, len(E_train) - 1)
        cov += shrink * np.trace(cov) / d * np.eye(d)
        self.precision = np.linalg.inv(cov)
        # PCA space for the Frechet distance
        self.mu_all = E_train.mean(0)
        u, s, vt = np.linalg.svd(E_train - self.mu_all, full_matrices=False)
        self.pca = vt[:min(PCA_DIM, d)].T                                  # (d, k)
        Z = (E_val - self.mu_all) @ self.pca
        self.val_mu, self.val_cov = Z.mean(0), np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1])
        # ATC threshold: fraction of validation windows above it equals validation accuracy
        conf = _softmax(logits_val).max(1)
        acc = float(np.mean(logits_val.argmax(1) == y_val))
        self.atc_t = float(np.quantile(conf, 1.0 - acc)) if 0.0 < acc < 1.0 else 0.0
        self.val_acc = acc

    def mahalanobis(self, E):
        d = E[:, None, :] - self.means[None, :, :]                          # (N, K, F)
        m = np.einsum("nkf,fg,nkg->nk", d, self.precision, d)
        return m.min(1)

    def frechet(self, E):
        Z = (E - self.mu_all) @ self.pca
        if len(Z) < 3:
            return float("nan")
        cov = np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1])
        cs = sqrtm(cov @ self.val_cov)
        cs = np.real(cs)
        return float(np.sum((Z.mean(0) - self.val_mu) ** 2) + np.trace(cov + self.val_cov - 2.0 * cs))


def score_batch(ref, E, logits, E_clean=None):
    """Scores of one batch (arrays of its windows). E_clean: embeddings of the clean copies, for the oracle only."""
    conf = _softmax(logits).max(1)
    out = {"msp": float(1.0 - conf.mean()),
           "atc": float(1.0 - np.mean(conf > ref.atc_t)),
           "mahal": float(ref.mahalanobis(E).mean()),
           "frechet": ref.frechet(E)}
    if E_clean is not None:
        cos = np.sum(E * E_clean, 1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(E_clean, axis=1) + 1e-8)
        out["oracle"] = float(1.0 - cos.mean())
    return out


def calibrate(ref, E_val, logits_val, batch_size, n_boot=300, q=0.95, seed=0):
    """Alarm thresholds: the q-quantile of each score over bootstrap batches of clean validation windows."""
    rng = np.random.default_rng([55000, seed])
    n = len(E_val)
    rows = [score_batch(ref, E_val[i], logits_val[i]) for i in
            (rng.integers(0, n, size=min(batch_size, n)) for _ in range(n_boot))]
    return {k: float(np.nanquantile([r[k] for r in rows], q)) for k in SCORES}
