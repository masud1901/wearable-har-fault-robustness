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
