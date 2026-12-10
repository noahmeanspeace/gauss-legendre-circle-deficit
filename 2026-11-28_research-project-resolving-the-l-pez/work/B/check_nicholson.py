"""Floating-point cross-check of the Nicholson integral. Run with SciPy installed."""

from math import atanh, exp, expm1, factorial, log1p, pi, sqrt

from scipy.integrate import quad
from scipy.special import eval_legendre, hyp2f1


def recur(n, z, q0):
    if n == 0:
        return q0
    old, current = q0, z * q0 - 1
    for k in range(1, n):
        old, current = current, ((2 * k + 1) * z * current - k * old) / (k + 1)
    return current


def exterior(n, u):
    z = 1 + u
    if u < 0.1:
        return recur(n, z, 0.5 * log1p(2 / u))
    constant = 2**n * factorial(n)**2 / factorial(2*n + 1)
    return constant * exp(-(n + 1) * log1p(u)) * hyp2f1(
        (n + 1)/2, (n + 2)/2, n + 1.5, exp(-2 * log1p(u))
    )


def check(n, x):
    s = (1 - x) * (1 + x)

    def integrand(t):
        u = exp(t)
        return sqrt(u / (u + 2 * s)) * exterior(n, u)

    integral, _ = quad(integrand, -110, 60, epsabs=2e-13, epsrel=2e-13,
                       points=[-40, -10, -2.302585092994046, 0, 3, 20])
    ferrers = recur(n, x, atanh(x))
    target = ferrers**2 + (pi * eval_legendre(n, x)/2)**2
    residual = abs(integral-target) / max(1, abs(target))
    print(f"{n:2d}  {x: .12f}  {integral: .15e}  {residual:.3g}")
    assert residual < 5e-11


if __name__ == "__main__":
    print(" n  x               direct integral         scaled absolute residual")
    for n, x in [(0, 0), (1, 0), (2, 1/sqrt(3)), (3, sqrt(3/5)),
                 (3, 0), (2, -0.37), (8, 0.99), (8, -expm1(-18))]:
        check(n, x)
