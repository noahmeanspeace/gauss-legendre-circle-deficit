"""Floating-point cross-check at Bessel nodes and both signs of the order."""
import math
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gamma, jv, kv


for lam in (0.25, 0.5, 0.8):
    mu = lam - 0.5
    for i in (1, 2, 3):
        mid = (i + mu / 2 - 0.25) * math.pi
        j = brentq(lambda z: jv(mu, z), mid - 1.2, mid + 1.2,
                   xtol=1e-14)
        scale = j*j
        # Density of y=2 sqrt(G_lam G_(1-lam)).
        def kernel(y):
            return kv(2*lam-1, y) / math.sqrt(1+y*y/(4*scale))
        left = quad(lambda t: 6*t**5*kernel(t**6), 0, 1, epsabs=2e-13)[0]
        right = quad(kernel, 1, math.inf, epsabs=2e-13, epsrel=2e-13)[0]
        v = left+right
        r = 2*v/(gamma(lam)*gamma(1-lam))
        direct = 2/(math.pi*j*jv(mu+1,j)**2)
        print(lam, i, 'edge kernel vs Bessel ratio', format(abs(r-direct), '.3g'))
