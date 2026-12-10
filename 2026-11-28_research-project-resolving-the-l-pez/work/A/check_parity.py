from fractions import Fraction as F

import mpmath as mp
import sympy as sp


def check():
    k, c = sp.symbols("k c")
    A, B = k**2 + c, (k + 2)**2 + c
    a, b = A + k, A + 3*k + 2
    assert sp.expand(a*a*B - b*b*A + 4*c*(k + 1)) == 0
    polynomial = 6*k**4 + 36*k**3 + 76*k**2 + 64*k + 16 + 2*c*k**2 - 8*c - 4*c**2
    assert sp.expand((A+B)*b**2 - 2*A*B**2 - polynomial) == 0
    scales = [F(2, 5), F(1)]
    K, c = F(49, 4), F(1, 4)
    U = [F(10021, 10000), F(10020, 10000)]
    r2 = [(K*s)/(K*s+c)*v for s, v in zip(scales, U)]
    defects = [s*(1-r) for s, r in zip(scales, r2)]
    assert r2[0] < r2[1] < 1 and U[0] > U[1] > 1
    assert defects[0] - defects[1] == F(1489, 2575000)
    mp.mp.dps = 55
    checked = 0
    for p in ("0.01", "0.15", "0.5", "0.9", "0.99"):
        lam = mp.mpf(p)
        c = lam*(1-lam)
        for n in range(1, 15):
            k = n+lam
            A = k*k + c
            m = mp.mpf(n)/2
            d = mp.pi/2*mp.gamma(m+mp.mpf("0.5"))*mp.gamma(m+lam)/(mp.gamma(m+1)*mp.gamma(m+lam+mp.mpf("0.5")))
            G = d*mp.sqrt(A)/mp.pi
            lower = G if n%2 else 1/(G*(1-c/(2*A**2)))
            assert lower > 1
            x, w = mp.gauss_quadrature(n, "jacobi", lam-mp.mpf("0.5"), lam-mp.mpf("0.5"))
            for node, weight in zip(x,w):
                s = 1-node**2
                L = mp.sqrt(k*k*s/(k*k*s+c))
                R = k*weight/(mp.pi*s**lam)
                assert R/L >= lower-mp.mpf("1e-48") and R < 1
                checked += 1
    print(f"Symbolic identities and rational comparison verified. Numerical normalization checks: {checked} nodes.")


if __name__ == "__main__":
    check()
