"""Independent, non-certifying comparisons using only moments and beta integrals."""
import mpmath as m

m.mp.dps = 35
half = m.mpf("0.5")


def small_rules(n, lam):
    mass = m.beta(half, lam + half)
    if n == 1:
        return [(m.mpf(0), mass)]
    if n == 2:
        return [(1 / m.sqrt(2 * lam + 2), mass / 2)]
    r2 = 3 / (2 * lam + 4)
    outer = m.beta(3 * half, lam + half) / (2 * r2)
    return [(m.mpf(0), mass - 2 * outer), (m.sqrt(r2), outer)]


def measure_r(n, lam, s):
    k = n + lam
    b = k + half
    mult = 2 * m.beta(lam, k + 1 - lam) / (m.beta(lam, k) * m.beta(half, b))
    def integrand(t):
        return (1 - t*t)**(b-1) * m.hyp2f1(1-lam, lam, k+1, 1-t*t/s)
    return mult * m.quad(integrand, [0, half, 1])


max_node = max_center = m.mpf(0)
count = 0
for value in ["0.05", "0.25", "0.5", "0.85", "1", "1.4", "2"]:
    lam = m.mpf(value)
    for n in (1, 2, 3):
        k = n + lam
        for x, w in small_rules(n, lam):
            s = 1 - x*x
            r = k*w/(m.pi*s**lam)
            max_node = max(max_node, abs(measure_r(n, lam, s) - r))
            count += 1
        g = lambda z: m.gamma(z + half) / m.gamma(z)
        center = k/(2*g((n+1)*half)*g((n+2*lam)*half))
        max_center = max(max_center, abs(measure_r(n, lam, 1) - center))
print("node classes", count, "maximum absolute error", m.nstr(max_node, 5))
print("center comparisons", 21, "maximum absolute error", m.nstr(max_center, 5))
