"""Population stability index, a simple check for drift in model scores."""
import numpy as np


def psi(reference_hist: list[int], scores: list[float]) -> float:
    current = np.histogram(scores, bins=np.linspace(0, 1, len(reference_hist) + 1))[0]
    ref = np.asarray(reference_hist, dtype=float) + 0.5  # avoid log(0) for empty bins
    cur = current + 0.5
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(((cur - ref) * np.log(cur / ref)).sum())
