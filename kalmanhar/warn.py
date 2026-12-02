"""Label free breakdown warning scores for a classifier on a batch of unlabeled windows.

A *batch* is a set of test windows (here: all windows of one subject under one condition). Every score is
computed from the batch's logits and penultimate embeddings only; higher always means "more likely broken".

  msp     1 - mean maximum softmax probability                          (Hendrycks & Gimpel 2017)
  atc     1 - fraction of windows above the confidence threshold that   (Garg et al. 2022, ATC)
          reproduces the accuracy of clean validation data
  mahal   mean over windows of the smallest Mahalanobis distance of the  (Lee et al. 2018)
          embedding to a class mean (tied, shrunk covariance of the training embeddings)
  frechet Frechet distance between the batch embedding Gaussian and the  (Deng & Zheng 2021 style, zero shot)
          clean training one, in a PCA space fitted on training embeddings
  oracle  1 - mean cosine similarity of each window's embedding to the embedding of its clean copy (NOT deployable:
          needs the clean window; kept as an upper bound)

Alarm threshold of every score: the 95th percentile of that score over bootstrap batches of clean validation
windows, each batch drawn from a single validation subject, as a test batch is (`calibrate`). The Frechet
reference comes from training embeddings, so that no calibration window is also part of the reference.
No fault data and no labels of test windows are ever used. The 5% target is not guaranteed: with few
validation subjects the threshold cannot cover the differences between people.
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
    """Statistics of the clean training and validation data that the scores are measured against.

    E_train = None is for a model without embeddings (the Random Forest): only msp and atc exist then."""

    def __init__(self, E_train, y_train, E_val, logits_val, y_val, shrink=1e-2):
        # ATC threshold: fraction of validation windows above it equals validation accuracy
        conf = _softmax(logits_val).max(1)
        acc = float(np.mean(logits_val.argmax(1) == y_val))
        self.atc_t = float(np.quantile(conf, 1.0 - acc)) if 0.0 < acc < 1.0 else 0.0
        self.val_acc = acc
        if E_train is None:
            return
        K = int(max(y_train.max(), y_val.max())) + 1
        d = E_train.shape[1]
        self.means = np.stack([E_train[y_train == k].mean(0) if (y_train == k).any() else E_train.mean(0)
                               for k in range(K)])
        centred = E_train - self.means[y_train]
        cov = centred.T @ centred / max(1, len(E_train) - 1)
        cov += shrink * np.trace(cov) / d * np.eye(d)
        self.precision = np.linalg.inv(cov)
        # whitening matrix W (precision = W W'): the distance is then a plain squared Euclidean one, computed by BLAS
        self.whiten = np.linalg.cholesky((self.precision + self.precision.T) / 2.0)
        self.white_means = self.means @ self.whiten
        # PCA space for the Frechet distance
        self.mu_all = E_train.mean(0)
        u, s, vt = np.linalg.svd(E_train - self.mu_all, full_matrices=False)
        self.pca = vt[:min(PCA_DIM, d)].T                                  # (d, k)
        Z = (E_train - self.mu_all) @ self.pca
        self.ref_mu, self.ref_cov = Z.mean(0), np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1])

    def mahalanobis(self, E):
        Z = np.asarray(E, dtype=np.float64) @ self.whiten                   # (N, F)
        m = (Z ** 2).sum(1)[:, None] - 2.0 * Z @ self.white_means.T + (self.white_means ** 2).sum(1)[None, :]
        return m.min(1)

    def frechet(self, E):
        Z = (E - self.mu_all) @ self.pca
        if len(Z) < 3:
            return float("nan")
        cov = np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1])
        cs = sqrtm(cov @ self.ref_cov)
        cs = np.real(cs)
        return float(np.sum((Z.mean(0) - self.ref_mu) ** 2) + np.trace(cov + self.ref_cov - 2.0 * cs))


def score_batch(ref, E, logits, E_clean=None):
    """Scores of one batch (arrays of its windows). E_clean: embeddings of the clean copies, for the oracle only."""
    conf = _softmax(logits).max(1)
    out = {"msp": float(1.0 - conf.mean()),
           "atc": float(1.0 - np.mean(conf > ref.atc_t)),
           "mahal": float("nan") if E is None else float(ref.mahalanobis(E).mean()),
           "frechet": float("nan") if E is None else ref.frechet(E)}
    if E_clean is not None:
        cos = np.sum(E * E_clean, 1) / (np.linalg.norm(E, axis=1) * np.linalg.norm(E_clean, axis=1) + 1e-8)
        out["oracle"] = float(1.0 - cos.mean())
    return out


def subject_batches(subjects, batch_size, n_boot, rng):
    """Indices of bootstrap batches, each from one subject; every subject gets the same number of batches."""
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    per_subject = -(-n_boot // len(groups))
    for g in groups:
        for _ in range(per_subject):
            yield g[rng.integers(0, len(g), size=min(batch_size, len(g)))]


def calibrate(ref, E_val, logits_val, subj_val, batch_size, n_boot=300, q=0.95, seed=0):
    """Alarm thresholds: the q-quantile of each score over single-subject batches of clean validation windows."""
    rng = np.random.default_rng([55000, seed])
    rows = [score_batch(ref, None if E_val is None else E_val[i], logits_val[i])
            for i in subject_batches(subj_val, batch_size, n_boot, rng)]
    cols = {k: np.array([r[k] for r in rows]) for k in SCORES}
    return {k: float("nan") if np.isnan(v).all() else float(np.nanquantile(v, q)) for k, v in cols.items()}
