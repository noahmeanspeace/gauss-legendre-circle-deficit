"""Run from any directory with Python 3, mpmath, NumPy, SciPy, and SymPy."""
from collections import Counter
from itertools import product

import mpmath as mp
import sympy as sp

from rules import SymmetricRule, deficit, divided_differences, midpoint, selections


def exact_cases():
    x, lam = sp.symbols("x lambda", real=True)
    c, u, t = sp.symbols("c u t")
    half = sp.Rational(1, 2)

    def moment(d):
        return 0 if d % 2 else sp.rf(half, d//2)/sp.rf(lam+1, d//2)

    v2 = 1/(2*(1+lam))
    v3 = 3/(2*(2+lam))
    expected = (x, x*x-v2, x*(x*x-v3))
    for n in (1, 2, 3):
        gram = sp.Matrix(n,n,lambda i,j: moment(i+j))
        coeff = gram.inv() * sp.Matrix([-moment(n+i) for i in range(n)])
        poly = x**n + sum(coeff[i]*x**i for i in range(n))
        assert sp.factor(poly-expected[n-1]) == 0
        # Nodes encoded by x^2, normalized weights per individual node.
        rows = {1: [(0,1,1)], 2: [(v2,half,2)],
                3: [(0,1-v2/v3,1),(v3,v2/(2*v3),2)]}[n]
        for d in range(0,2*n,2):
            assert sp.factor(sum(mult*w*z**(d//2) for z,w,mult in rows)-moment(d)) == 0
    # Quadratic gamma step, single-ratio quartic, and Legendre n=3 slope.
    assert sp.expand((u*u+u+c)**2*((u-1)**2+c) -
                     (u*u-u+c)**2*((u+1)**2+c)-4*c*u) == 0
    V = (t-sp.Rational(1,4))**2 + sp.Rational(1,16)
    assert sp.expand((t+half)**4*V-t**4*V.subs(t,t+1)-(4*t+1)/128) == 0
    # Bounds 333/106 < pi < 355/113 suffice for every strict rational bound.
    p2lo, p2hi = sp.Rational(333,106)**2, sp.Rational(355,113)**2
    for n, rows in [(1,[(1,2)]),(2,[(sp.Rational(2,3),1)]),
                    (3,[(sp.Rational(2,5),sp.Rational(5,9)),(1,sp.Rational(8,9))])]:
        k = n+half
        for s,w in rows:
            assert s-(k*w)**2/p2lo > 0
            assert s-(k*w)**2/p2hi < s/(1+4*k*k*s)
    assert 1-sp.Rational(3185,324)/p2lo > 0
    # Inward endpoint derivatives of the first nonvacuous nodal slope.
    outer = 1-v3
    row_weights = [(outer,v2/(2*v3)), (sp.Integer(1),1-v2/v3)]
    log2 = sp.log(2)
    for e, expected_slope in [(0,(16*log2-11)/3),(1,sp.Rational(25,6)-6*log2)]:
        inward = []
        for scale,fraction in row_weights:
            log_derivative = (1/(3+lam)+sp.digamma(lam+half)-sp.digamma(lam+1)
                              +sp.diff(fraction,lam)/fraction-sp.log(scale)
                              -lam*sp.diff(scale,lam)/scale)
            inward.append(((1-2*e)*(-2*scale)*log_derivative).subs(lam,e))
        deriv = (inward[1]-inward[0])/(1-outer.subs(lam,e))
        assert sp.simplify(sp.expand_log(deriv,force=True)-expected_slope) == 0
    z = sp.Rational(1,3)
    lb = 2*sum(z**(2*j+1)/(2*j+1) for j in range(5))
    ub = lb+2*z**11/(11*(1-z*z))
    assert (16*lb-11)/3 > 0 and sp.Rational(25,6)-6*ub > 0
    print("Exact moments, low-degree monic roots and weights, Legendre strict bounds, gamma algebra: PASS")


LAM = ("1e-24", ".001", ".1", ".25", ".499999999999", ".5",
       ".500000000001", ".75", ".9", ".999", "0." + "9"*24)
DEGREES = (1,2,3,4,5,6,7,8,9,12,16,17,25,33,65)


def sweep(dps):
    with mp.workdps(dps):
        tol = mp.mpf(10)**(7-dps)
        values, minima, counts = {}, {}, Counter()
        worst_moment = worst_endpoint = worst_equality = worst_endpoint_dd = mp.mpf(0)

        def record(kind, loc, value):
            assert value > 0, (kind, loc, value)
            values[kind, loc] = value
            counts[kind] += 1
            if kind not in minima or value < minima[kind][0]:
                minima[kind] = (value, loc)

        for param, n in product(("0","1")+LAM, DEGREES):
            lam = mp.mpf(param)
            k, c = n+lam, lam*(1-lam)
            rule = SymmetricRule(n,lam)
            rows = rule.half_rule()
            # Odd powers vanish by construction. Test every even moment to 2n-2.
            powers = [mp.mpf(1)]*len(rows)
            target = rule.mass
            for j in range(n):
                quad = mp.fsum((2 if x else 1)*w*v for (x,w),v in zip(rows,powers))
                err = abs(quad/target-1)
                assert err < tol, (param,n,j,err)
                worst_moment = max(worst_moment,err)
                powers = [v*x*x for (x,_),v in zip(rows,powers)]
                target *= (j+mp.mpf(".5"))/(j+1+lam)
            data = [deficit(n,lam,x,w) for x,w in rows]
            scales, _, ds = zip(*data)
            U = midpoint(n,lam)
            centre = (1-U)*(1+U)
            if not c:
                for i,((x,w),(s,r,D)) in enumerate(zip(rows,data),1):
                    theta = (i-mp.mpf(".5"))*mp.pi/n if not lam else i*mp.pi/(n+1)
                    expected_w = mp.pi/n if not lam else mp.pi*mp.sin(theta)**2/(n+1)
                    err = max(abs(x-mp.cos(theta)),abs(w/expected_w-1),
                              abs(r-1),abs(D),abs(centre))
                    worst_endpoint = max(err,worst_endpoint)
                    assert err < tol
                    counts["endpoint scales"] += 1
                dd = divided_differences(scales,ds)
                for idx in selections(len(scales)):
                    err = abs(dd(idx))
                    worst_endpoint_dd = max(err,worst_endpoint_dd)
                    counts["endpoint DD"] += 1
                    assert err < mp.mpf(10)**(30-dps)
                dd.cache_clear()
                continue
            record("midpoint upper gap",(param,n), c/(k*k+c)-centre)
            for i,(s,r,D) in enumerate(data):
                loc = (param,n,i)
                bound = c*s/(k*k*s+c)
                record("D",loc,D)
                record("rational gap",loc,bound-D)
                if rows[i][0]:
                    record("envelope gap",loc,centre-D)
                    record("bound gap",loc,c/(k*k+c)-bound)
                else:
                    err = max(abs(D-centre),abs(bound-c/(k*k+c)))
                    worst_equality = max(worst_equality,err)
                    assert err < tol
                    counts["zero equality"] += 1
            dd = divided_differences(scales,ds)
            for idx in selections(len(scales)):
                order = len(idx)-1
                record("signed DD",(param,n,idx),(-1)**(order-1)*dd(idx))
                counts["order "+str(order)] += 1
            dd.cache_clear()
        print("precision",dps,"moments",mp.nstr(worst_moment,6),"Chebyshev",
              mp.nstr(worst_endpoint,6),"zero equality",mp.nstr(worst_equality,6),
              "endpoint DD",mp.nstr(worst_endpoint_dd,6),flush=True)
        print("counts", {k:v for k,v in counts.items() if not k.startswith("order ")},
              "maximum order", max(int(k[6:]) for k in counts if k.startswith("order ")))
        for name,(v,loc) in minima.items():
            print("min",name,mp.nstr(v,10),loc)
        return values


def sharpness():
    with mp.workdps(65):
        for lam in map(mp.mpf,(".001",".25",".5",".999")):
            ratios = []
            for n in (1,9,65,257,1025):
                x,w = SymmetricRule(n,lam).node(0)
                D = deficit(n,lam,x,w)[2]
                ratios.append((n+lam)**2*D/(lam*(1-lam)))
            assert all(0<a<b<1 for a,b in zip(ratios,ratios[1:]))
            print("sharpness",mp.nstr(lam,6),*[mp.nstr(v,12) for v in ratios])
        for lam,n in product(map(mp.mpf,("1.000000000000000000000001","1.5","3.25")),(1,2,3,9,16)):
            rule = SymmetricRule(n,lam)
            assert all(deficit(n,lam,x,w)[2] < 0 for x,w in rule.half_rule())
        print("lambda > 1 sign reversal: PASS")


if __name__ == "__main__":
    exact_cases()
    low, high = sweep(100), sweep(155)
    assert low.keys() == high.keys()
    with mp.workdps(155):
        delta, key = max((abs(v/high[k]-1),k) for k,v in low.items())
        print("max relative drift across all positive gaps and DDs",mp.nstr(delta,9),key)
        assert delta < mp.mpf("1e-40")
    sharpness()
