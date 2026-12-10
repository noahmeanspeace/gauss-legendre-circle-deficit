"""Independent tests of transported Gaussian rules, mixture, powers and edge."""
from itertools import combinations, product

import mpmath as mp
import numpy as np
from scipy.integrate import quad
from scipy.special import gamma, kv, roots_jacobi

from rules import SymmetricRule, deficit, divided_differences, midpoint


def jacobi_moment_rule(m, alpha, beta):
    # z=(1+y)/2; orthonormalize 1,z,... by Cholesky of the moment matrix.
    moments = [2**(alpha+beta+1)*mp.beta(beta+j+1,alpha+1) for j in range(2*m)]
    gram = mp.matrix([[moments[i+j] for j in range(m)] for i in range(m)])
    shifted = mp.matrix([[moments[i+j+1] for j in range(m)] for i in range(m)])
    inv = mp.inverse(mp.cholesky(gram))
    nodes, vectors = mp.eigsy(inv*shifted*inv.T)
    return [(2*z-1,moments[0]*vectors[0,i]**2) for i,z in enumerate(nodes)]


def jacobi_lines():
    with mp.workdps(76):
        maximum = mp.mpf(0)
        num, numdd = 0, 0
        for a,b,m in product(("-.4999999","-.25","0",".31",".4999999"),
                             ("-.5",".5"),(1,2,3,6)):
            alpha,beta = mp.mpf(a),mp.mpf(b)
            lam, c = alpha+mp.mpf(".5"), mp.mpf(".25")-alpha**2
            n = 2*m+int(beta>0)
            h = m+(alpha+beta+1)/2
            symmetric = SymmetricRule(n,lam).half_rule()[:m]
            direct = list(reversed(jacobi_moment_rule(m,alpha,beta)))
            reflected = jacobi_moment_rule(m,beta,alpha)
            ts, ds = [], []
            for (x,w),(y,W),(yr,Wr) in zip(symmetric,direct,reflected,strict=True):
                t = (1-y)/2
                q = h*W/(mp.pi*(1-y)**(alpha+mp.mpf(".5"))*(1+y)**(beta+mp.mpf(".5")))
                predW = 2**(alpha+mp.mpf("1.5"))*w*((1+y) if beta>0 else 1)
                s,r,D = deficit(n,lam,x,w)
                value = t*(1-q*q)
                maximum = max(maximum,abs(t-s),abs(q-r),abs(predW/W-1),
                              abs(y+yr),abs(W/Wr-1),abs(value-D))
                assert 0 < value < c*t/(4*h*h*t+c)
                ts.append(t)
                ds.append(value)
                num += 1
            diff = divided_differences(ts,ds)
            for size in range(2,m+1):
                for idx in combinations(range(m),size):
                    assert (-1)**size * diff(idx) > 0
                    numdd += 1
        assert maximum < mp.mpf("1e-60")
        print("Jacobi and reflections: nodes",num,"signed DDs",numdd,"worst residual",
              mp.nstr(maximum,8),flush=True)


def beta_grid(order, p, q):
    x,w = roots_jacobi(order,q-1,p-1)
    return (x+1)/2, w/w.sum()


def positive_kernel(scales, indices, n, lam, order):
    # A=B*Y/(1-Y), Y~Beta(1-lambda,k). Independent copies on a product grid.
    b,wb = beta_grid(order,lam,n+1)
    y,wy = beta_grid(order,1-lam,n+lam)
    atoms = (b[:,None]*(y/(1-y))).ravel()
    weights = (wb[:,None]*wy).ravel()
    pair_weights = weights[:,None]*weights
    total = np.zeros(len(indices))
    for j in range(order):
        v = np.sin(np.pi*(j+0.5)/(2*order))**2
        H = v*atoms[:,None]+(1-v)*atoms
        for i,idx in enumerate(indices):
            if len(idx)==1:
                s = scales[idx[0]]
                integrand = s*H/(s+H)
            else:
                integrand = H**2
                for k in idx:
                    integrand = integrand/(scales[k]+H)
            total[i] += np.sum(pair_weights*integrand)/order
    return total


def mixture_kernel():
    with mp.workdps(65):
        idx = [(2,), (0,4), (0,2,4), (0,1,3,4), (0,1,2,3,4)]
        for lam in map(mp.mpf,(".25",".5",".75")):
            n = 9
            data = [deficit(n,lam,x,w) for x,w in SymmetricRule(n,lam).half_rule()]
            scales,_,ds = zip(*data)
            diff = divided_differences(scales,ds)
            target = np.array([float(abs(diff(v))) for v in idx])
            errors = []
            for order in (12,20,32):
                approx = positive_kernel(tuple(map(float,scales)),idx,n,float(lam),order)
                errors.append(np.max(abs(approx/target-1)))
            assert errors[-1] < 3e-9
            print("positive kernel",float(lam),"max relative errors",errors,flush=True)


def low_degree_R(s, lam):
    # The Cauchy integral of x against the symmetric weight, at x=sqrt(1-s).
    # Integrating the geometric series outside [-1,1] gives the Gauss series;
    # either lip of its cut gives the same squared modulus.
    mass = mp.beta(mp.mpf(".5"),lam+mp.mpf(".5"))
    f = mp.hyp2f1(1,mp.mpf(".5"),lam+1,1/(1-s))-1
    return (1+lam)*mass/mp.pi*s**(1-lam)*abs(f)**2


def quadrature_R(n, lam, s):
    # Euler-integrate the beta-prime factor of the unsquared I(s) first.
    k, half = n+lam, mp.mpf(".5")
    pref = 2*mp.beta(lam,k+1-lam)/(mp.beta(lam,k)*mp.beta(half,k+half))
    def integrand(theta):
        return mp.cos(theta)**(2*k)*mp.hyp2f1(1-lam,lam,k+1,1-mp.sin(theta)**2/s)
    return pref*mp.quad(integrand,[0,mp.pi/4,mp.pi/2])


def interpolation():
    with mp.workdps(43):
        worst = mp.mpf(0)
        for param,n in product((".25",".5",".875"),(1,2,3,6)):
            lam = mp.mpf(param)
            pairs = [(mp.mpf(1),midpoint(n,lam))]
            for x,w in SymmetricRule(n,lam).half_rule():
                s,r,_ = deficit(n,lam,x,w)
                pairs.append((s,r))
            if n==1:
                for s in map(mp.mpf,(".01",".2",".8")):
                    pairs.append((s,low_degree_R(s,lam)))
            for s,expected in pairs:
                worst = max(worst,abs(quadrature_R(n,lam,s)-expected))
        assert worst < mp.mpf("1e-38")
        print("integrated R at nodes, midpoint, and off-grid: max abs",mp.nstr(worst,8),flush=True)


def powers(dps):
    with mp.workdps(dps):
        results = []
        for lam in map(mp.mpf,(".1",".25",".5",".75",".9")):
            b = min(lam,1-lam)
            for scale in (mp.mpf(".01"),mp.mpf("1e-44")):
                ss = [scale*j for j in range(1,6)]
                rr = [low_degree_R(s,lam) for s in ss]
                for factor in map(mp.mpf,(".99","1","1.25")):
                    a = factor/b
                    # Drop the affine part before differencing at orders >=2.
                    errors = [-s*r**a for s,r in zip(ss,rr)]
                    dd = divided_differences(ss,errors)
                    slopes = 1+dd((0,1))
                    signs = [(-1)**(d-1)*dd(tuple(range(d+1))) for d in (2,3,4)]
                    if factor<=1:
                        assert slopes>0 and all(v>0 for v in signs)
                    if factor>1 and scale < mp.mpf("1e-40"):
                        assert signs[1] < 0
                        print("supercritical lambda,a,third DD",mp.nstr(lam,3),mp.nstr(a,8),
                              mp.nstr(signs[1],10))
                    results.extend(signs)
        return results


def bessel_edge():
    with mp.workdps(65):
        for param in (".1",".25",".5",".75",".9"):
            lam = mp.mpf(param)
            mu = lam-mp.mpf(".5")
            ts, ds = [], []
            for i in range(1,8):
                lo,hi = ((i-1)*mp.pi if i>1 else mp.mpf(".001")),i*mp.pi
                root = mp.findroot(lambda z: mp.besselj(mu,z),(lo,hi),solver="anderson")
                assert lo<root<hi and abs(mp.besselj(mu,root)) < 100*mp.eps
                t = root*root
                D = t-4/(mp.pi**2*mp.besselj(mu+1,root)**4)
                assert 0<D<lam*(1-lam)
                ts.append(t)
                ds.append(D)
            diff = divided_differences(ts,ds)
            for size in range(2,len(ts)+1):
                for idx in combinations(range(len(ts)),size):
                    assert (-1)**size*diff(idx) > 0
            # 2*K_{2lambda-1}(u)/[Gamma(lambda)Gamma(1-lambda)] is
            # the density of u=2*sqrt(G_lambda G_{1-lambda}).
            integral_error = 0
            for t,D in zip(ts,ds):
                ft,fl = float(t),float(lam)
                def integrand(u):
                    p = u*u/(4*ft)
                    h = np.sqrt(1+p)
                    return kv(2*fl-1,u)*p/(h*(h+1))
                I,_ = quad(integrand,0,np.inf,epsabs=1e-17,epsrel=5e-13,limit=200)
                one_minus_R = 2*I/(gamma(fl)*gamma(1-fl))
                computed = ft*one_minus_R*(2-one_minus_R)
                integral_error = max(integral_error,abs(computed-float(D)))
            assert integral_error<3e-12
            finite_errors = []
            for n in (16,64,256,1024):
                rule = SymmetricRule(n,lam)
                k = n+lam
                worst = mp.mpf(0)
                for t,D in zip(ts[:3],ds[:3]):
                    x,w = rule.node(mp.cos(mp.sqrt(t)/k))
                    s,_,val = deficit(n,lam,x,w)
                    assert abs(k*mp.acos(x)-mp.sqrt(t)) < mp.mpf(".08")
                    worst = max(worst,abs(k*k*val-D))
                finite_errors.append(worst)
            assert all(b<a for a,b in zip(finite_errors,finite_errors[1:]))
            print("edge",param,"first/7th",mp.nstr(ds[0],10),mp.nstr(ds[-1],10),
                  "integral residual",format(integral_error,".3g"),"finite discrepancies",
                  *[mp.nstr(e,6) for e in finite_errors],flush=True)


if __name__ == "__main__":
    jacobi_lines()
    mixture_kernel()
    interpolation()
    first, second = powers(115), powers(165)
    with mp.workdps(165):
        drift = max(abs(a/b-1) for a,b in zip(first,second,strict=True))
        print("power DD max relative drift",mp.nstr(drift,8),flush=True)
        assert drift<mp.mpf("1e-35")
    bessel_edge()
