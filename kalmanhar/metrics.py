"""Subject-averaged classification metrics and bootstrap confidence intervals."""
import numpy as np


def macro_f1(y, pred, classes):
    scores = []
    for c in range(classes):
        tp = np.sum((y == c) & (pred == c))
        fp = np.sum((y != c) & (pred == c))
        fn = np.sum((y == c) & (pred != c))
        scores.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(scores))


def classification_metrics(y, pred, subject, classes):
    """Mean over test subjects of per-subject accuracy and macro-F1."""
    subject_scores = []
    for sid in np.unique(subject):
        m = subject == sid
        subject_scores.append((float(np.mean(y[m] == pred[m])), macro_f1(y[m], pred[m], classes)))
    return float(np.mean([x[0] for x in subject_scores])), float(np.mean([x[1] for x in subject_scores]))


def subject_metrics(y, pred, subject, classes):
    result = []
    for sid in np.unique(subject):
        m = subject == sid
        result.append((int(sid), float(np.mean(y[m] == pred[m])),
                       macro_f1(y[m], pred[m], classes)))
    return result


def bootstrap_ci(values, seed, draws=2000):
    """Mean and 95% percentile bootstrap CI over `values` (one value per subject)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(1)
    return float(values.mean()), float(np.quantile(samples, .025)), float(np.quantile(samples, .975))


def bootstrap_test(values, seed, draws=2000, margin=None):
    """Paired bootstrap over subjects for a mean difference.

    Returns dict(mean, lo95, hi95, lo90, hi90, p, equivalent): p is the two-sided bootstrap p-value for
    mean != 0 (twice the smaller tail mass of the bootstrap distribution at 0); `equivalent` is the TOST
    decision at level 0.05 for |mean| < margin (the 90% interval lies inside (-margin, margin)).
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(1)
    p = 2.0 * min(np.mean(samples <= 0.0), np.mean(samples >= 0.0))
    out = {"mean": float(values.mean()),
           "lo95": float(np.quantile(samples, .025)), "hi95": float(np.quantile(samples, .975)),
           "lo90": float(np.quantile(samples, .05)), "hi90": float(np.quantile(samples, .95)),
           "p": float(min(1.0, max(p, 1.0 / draws)))}
    out["equivalent"] = bool(margin is not None and out["lo90"] > -margin and out["hi90"] < margin)
    return out


def bh_fdr(p_values, q=0.05):
    """Benjamini-Hochberg: adjusted q-values and rejection decisions at FDR level q."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p, p.astype(bool)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    qv = np.empty(n)
    qv[order] = np.minimum(adj, 1.0)
    return qv, qv <= q
