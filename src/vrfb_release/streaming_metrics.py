"""Bounded-memory primary aggregation; independent verifier reads Parquet separately."""
import numpy as np
EPS = 1e-12

class Accumulator:

    def __init__(self, H):
        self.a = np.zeros((H, 9), dtype='float64')
        self.minimum = np.full(H, np.inf)
        self.maximum = np.full(H, -np.inf)

    def add(self, y, p, current=None):
        y = np.asarray(y, dtype='float64')
        p = np.asarray(p, dtype='float64')
        assert y.shape == p.shape and y.ndim == 2
        assert np.isfinite(y).all() and np.isfinite(p).all(), 'Explicit model failure: retain prediction chunk and record failed origins before resuming unaffected models.'
        e = p - y
        r = np.zeros_like(p) if current is None else np.asarray(current, dtype='float64') * p
        self.a += np.stack([np.full(p.shape[1], len(p)), np.abs(e).sum(0), (e * e).sum(0), y.sum(0), (y * y).sum(0), r.sum(0), (r * r).sum(0), np.abs(r).sum(0), e.sum(0)], axis=1)
        self.minimum = np.minimum(self.minimum, p.min(0))
        self.maximum = np.maximum(self.maximum, p.max(0))

def scalar(a, minp=None, maxp=None):
    (n, sa, ss, sy, sy2, sr, sr2, sar, se) = np.asarray(a).sum(axis=0)
    sst = float(sy2 - sy * sy / n)
    std = float(np.sqrt(max(0, sr2 / n - (sr / n) ** 2)))
    den = float(sar / n + EPS)
    return {'N': int(n), 'MAE': float(sa / n), 'RMSE': float(np.sqrt(ss / n)), 'R2': float(1 - ss / sst) if sst > 1e-24 else None, 'SSE': float(ss), 'SST': sst, 'bias_V': float(se / n), 'Lbal_W': float(sar / n), 'Cphys': float(1 / (1 + std / den)), 'residual_mean_W': float(sr / n), 'residual_std_W': std, 'power_denominator_W': den, 'Vpred_min': float(np.min(minp)) if minp is not None else None, 'Vpred_max': float(np.max(maxp)) if maxp is not None else None}

def curve(a):
    a = np.asarray(a)
    cs = np.cumsum(a, axis=0)
    n = cs[:, 0]
    sst = cs[:, 4] - cs[:, 3] ** 2 / n
    std = np.sqrt(np.maximum(0, cs[:, 6] / n - (cs[:, 5] / n) ** 2))
    c = 1 / (1 + std / (cs[:, 7] / n + EPS))
    out = []
    for j in range(len(a)):
        out.append({'h': j + 1, 'n_origins': int(a[j, 0]), 'N': int(n[j]), 'MAE': float(cs[j, 1] / n[j]), 'RMSE': float(np.sqrt(cs[j, 2] / n[j])), 'R2': float(1 - cs[j, 2] / sst[j]) if sst[j] > 1e-24 else None, 'Cphys': float(c[j]), 'prefix_SSE': float(cs[j, 2]), 'prefix_SST': float(sst[j]), 'prefix_sum_y': float(cs[j, 3]), 'prefix_sum_y2': float(cs[j, 4]), 'prefix_sum_residual': float(cs[j, 5]), 'prefix_sum_residual2': float(cs[j, 6]), 'prefix_sum_abs_residual': float(cs[j, 7]), 'step_N': int(a[j, 0]), 'step_SSE': float(a[j, 2]), 'step_SAE': float(a[j, 1]), 'step_sum_y': float(a[j, 3]), 'step_sum_y2': float(a[j, 4]), 'step_RMSE': float(np.sqrt(a[j, 2] / a[j, 0])), 'step_MAE': float(a[j, 1] / a[j, 0])})
    return out
