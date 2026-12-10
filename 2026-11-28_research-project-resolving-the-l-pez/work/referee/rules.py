"""Gaussian data from a monic recurrence and the diagonal reproducing kernel."""
from functools import lru_cache
from itertools import combinations

import mpmath as mp
import numpy as np
from scipy.linalg import eigh_tridiagonal


class SymmetricRule:
    def __init__(self, n, lam):
        self.n, self.lam = n, mp.mpf(lam)
        lam = self.lam
        self.mass = mp.beta(mp.mpf(".5"), lam + mp.mpf(".5"))
        # b_1 has a removable singularity at lambda = 0.
        self.b = [0, 1 / (2 * (1 + lam))]
        for j in range(2, n):
            self.b.append(j * (j + 2 * lam - 1) /
                          (4 * (j + lam) * (j + lam - 1)))
        self.norms = [self.mass]
        for j in range(1, n):
            self.norms.append(self.norms[-1] * self.b[j])

    def evaluate(self, x, kernel=False):
        p, q, dp, dq = mp.mpf(1), x, mp.mpf(0), mp.mpf(1)
        diagonal = 1 / self.mass
        for j in range(1, self.n):
            if kernel:
                diagonal += q*q / self.norms[j]
            p, q, dp, dq = q, x*q - self.b[j]*p, dq, q + x*dq - self.b[j]*dp
        return q, dq, diagonal

    def node(self, seed):
        x = mp.mpf(seed)
        for _ in range(12):
            p, dp, _ = self.evaluate(x)
            step = p / dp
            x -= step
            if abs(step) < 8 * mp.eps:
                break
        p, dp, diagonal = self.evaluate(x, kernel=True)
        assert abs(p / dp) < 10 * mp.eps and abs(x) < 1
        return x, 1 / diagonal

    def half_rule(self):
        n = self.n
        if n == 1:
            return [self.node(0)]
        seeds = eigh_tridiagonal(np.zeros(n), np.sqrt([float(self.b[j])
                                 for j in range(1, n)]), eigvals_only=True)
        # Fixed parity, avoiding numerical clustering or double counting at zero.
        rows = [self.node(float(seed)) for seed in reversed(seeds[(n+1)//2:])]
        if n % 2:
            rows.append(self.node(0))
        assert all(a[0] > b[0] >= 0 for a, b in zip(rows, rows[1:]))
        return rows


def deficit(n, lam, x, w):
    s = 1-x*x
    r = (n+lam)*w/(mp.pi*s**lam)
    return s, r, s*(1-r)*(1+r)


def midpoint(n, lam):
    def g(t):
        return mp.gammaprod([t+mp.mpf(".5")], [t])
    return (n+lam)/(2*g(mp.mpf(n+1)/2)*g(n/2+lam))


def divided_differences(scales, values):
    @lru_cache(None)
    def evaluate(indices):
        if len(indices) == 1:
            return values[indices[0]]
        return ((evaluate(indices[1:]) - evaluate(indices[:-1])) /
                (scales[indices[-1]] - scales[indices[0]]))
    return evaluate


def selections(m):
    if m <= 9:
        for size in range(2, m+1):
            yield from combinations(range(m), size)
    else:
        # Every consecutive block, endpoint pairs and multi-stride subsets.
        indices = tuple(range(m))
        groups = {(0,i) for i in range(1,m)} | {(i,m-1) for i in range(m-1)}
        for stride in (1,2,3):
            for start in range(m):
                seq = indices[start::stride]
                groups.update(seq[:length] for length in range(2, len(seq)+1))
        yield from sorted(groups)
