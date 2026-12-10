"""Replay the Legendre node certificate using only integer and rational arithmetic."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb
from pathlib import Path
from time import perf_counter


ROOT_BITS = 176
WORK_BITS = 224
REPORT_BITS = 72
SCALE = 1 << WORK_BITS
DEFAULT_MAX = 128
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "certificates" / "results.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ceildiv(a, b):
    return -((-a) // b)


@dataclass(frozen=True)
class Box:
    """Closed interval with integer endpoints in units of 2**(-WORK_BITS)."""

    lo: int
    hi: int

    def __add__(self, other):
        return Box(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Box(self.lo - other.hi, self.hi - other.lo)

    def __mul__(self, other):
        corners = (self.lo * other.lo, self.lo * other.hi,
                   self.hi * other.lo, self.hi * other.hi)
        return Box(min(corners) // SCALE, ceildiv(max(corners), SCALE))

    def square(self):
        endpoints = (self.lo ** 2, self.hi ** 2)
        lower = 0 if self.lo <= 0 <= self.hi else min(endpoints)
        return Box(lower // SCALE, ceildiv(max(endpoints), SCALE))

    def times(self, numerator, denominator=1):
        require(denominator > 0, "scalar denominator")
        endpoints = (self.lo * numerator, self.hi * numerator)
        return Box(min(endpoints) // denominator, ceildiv(max(endpoints), denominator))

    def reciprocal(self):
        require(self.lo > 0, "positive reciprocal argument")
        return Box(SCALE ** 2 // self.hi, ceildiv(SCALE ** 2, self.lo))

    def intersect(self, other):
        lower, upper = max(self.lo, other.lo), min(self.hi, other.hi)
        require(lower <= upper, "independent intervals disjoint")
        return Box(lower, upper)

    def report(self):
        unit = 1 << (WORK_BITS - REPORT_BITS)
        return [str(self.lo // unit), str(ceildiv(self.hi, unit))]


def point(k):
    return Box(k * SCALE, k * SCALE)


ONE = point(1)
ZERO = point(0)


def as_rational(v):
    return ONE.times(v.numerator, v.denominator)


def atan_inverse(q, terms):
    partial = sum((Fraction((-1) ** j, (2*j+1) * q ** (2*j+1))
                   for j in range(terms)), Fraction(0))
    following = partial + Fraction((-1) ** terms, (2*terms+1) * q ** (2*terms+1))
    return min(partial, following), max(partial, following)


@lru_cache(maxsize=1)
def pi_box():
    a, b = atan_inverse(5, 56)
    c, d = atan_inverse(239, 18)
    lower, upper = 16*a - 4*d, 16*b - 4*c
    require(3 < lower < upper < 4, "Machin bounds")
    return Box(as_rational(lower).lo, as_rational(upper).hi)


@lru_cache(maxsize=None)
def legendre_coefficients(n):
    """Coefficients of 2**n P_n from Rodrigues, in increasing powers."""
    coeffs = [0] * (n+1)
    for j in range(n//2+1):
        coeffs[n-2*j] = (-1) ** j * comb(n,j) * comb(2*n-2*j,n)
    require(sum(coeffs) == 1 << n, "Rodrigues normalization")
    return tuple(coeffs)


def exact_sign(coeffs, t):
    """Sign at t/2**ROOT_BITS via homogeneous integer Horner evaluation."""
    value = coeffs[-1]
    shift = 0
    for c in reversed(coeffs[:-1]):
        shift += ROOT_BITS
        value = value*t + (c << shift)
    return (value > 0) - (value < 0)


def derivative_at(coeffs, x, n):
    value = ZERO
    for j in range(n, 0, -1):
        value = value*x + point(j*coeffs[j])
    return value.times(1, 1 << n)


def kernel_weight(n, x):
    previous, current = ZERO, ONE
    kernel = ZERO
    for j in range(n):
        kernel += current.square().times(2*j+1)
        if j+1 < n:
            previous, current = current, ((x*current).times(2*j+1)
                                          - previous.times(j)).times(1,j+1)
    return kernel.reciprocal().times(2)


def ferrers_at_zero(n):
    """Values P_n(0), Q_n(0) from the Bonnet recurrence at x=0."""
    p, q = (Fraction(1), Fraction(0)), (Fraction(0), Fraction(-1))
    for k in range(1,n):
        p = p[1], -k*p[0]/(k+1)
        q = q[1], -k*q[0]/(k+1)
    return p[1], q[1]


def center(n, coeffs):
    """Symbolically check the coefficients of pi or 1/pi in R_n(1)."""
    m = n//2
    b = Fraction(comb(2*m,m), 4**m)
    kappa = Fraction(2*n+1,2)
    p, q = ferrers_at_zero(n)
    if n % 2:
        # Gamma((n+1)/2)/Gamma((n+2)/2) = c/sqrt(pi).
        c = 2/((2*m+1)*b)
        amplitude = kappa*c**2/2
        derivative = Fraction(coeffs[1],2**n)
        require(p == 0 and amplitude == 2*kappa*q*q, "odd Ferrers center")
        require(Fraction(2,1)/derivative**2 == amplitude/kappa, "odd central weight")
        r = as_rational(amplitude)*pi_box().reciprocal()
        pi_power = -1
    else:
        # Gamma((n+1)/2)/Gamma((n+2)/2) = sqrt(pi)*b.
        amplitude = kappa*b**2/2
        require(q == 0 and amplitude == kappa*p*p/2, "even Ferrers center")
        r = as_rational(amplitude)*pi_box()
        pi_power = 1
    return ONE-r.square(), {"R_pi_power": pi_power, "R_coefficient": str(amplitude)}


def metadata():
    return {"schema": "legendre-circle-dyadic-v1", "root_bits": ROOT_BITS,
            "working_bits": WORK_BITS, "reported_bits": REPORT_BITS,
            "pi_working_numerators": [str(pi_box().lo), str(pi_box().hi)],
            "atan_terms_5_239": [56,18]}


def certify_degree(n, brackets):
    require(type(n) is int and n > 0 and len(brackets) == n, "degree coverage")
    coeffs = legendre_coefficients(n)
    envelope, center_record = center(n, coeffs)
    four_k = (2*n+1)**2
    uniform = ONE.times(1,1+four_k)
    original = ONE.times(1,four_k)
    require(0 < envelope.lo <= envelope.hi < uniform.lo, f"central bound n={n}")
    rows, deltas, wts, abscissas = [], [], [], []
    bound = 1 << ROOT_BITS
    shift = WORK_BITS-ROOT_BITS
    for j,(lo,hi) in enumerate(brackets):
        label = f"n={n}, i={j+1}"
        require(type(lo) is int and type(hi) is int, "integer endpoints " + label)
        require(-bound < lo <= hi < bound, "interior " + label)
        require(j == 0 or brackets[j-1][1] < lo, "ordered " + label)
        require((lo,hi) == (-brackets[n-j-1][1], -brackets[n-j-1][0]), "reflection " + label)
        if lo == hi:
            require(lo == 0 and n%2 == 1 and j == n//2
                    and exact_sign(coeffs,0) == 0, "exact origin " + label)
        else:
            require(hi == lo+1 and exact_sign(coeffs,lo)*exact_sign(coeffs,hi) == -1,
                    "sign change " + label)
            require(lo*hi > 0, "noncentral strict sign " + label)

        x = Box(lo << shift,hi << shift)
        s = ONE-x.square()
        weight_d = (s*derivative_at(coeffs,x,n).square()).reciprocal().times(2)
        weight_k = kernel_weight(n,x)
        weight = weight_d.intersect(weight_k)
        require(weight.lo > 0, "positive weight " + label)
        y = (weight*pi_box().reciprocal()).times(2*n+1,2)
        delta = s-y.square()
        sharp = s*(ONE+s.times(four_k)).reciprocal()
        require(0 < delta.lo <= delta.hi < min(sharp.lo,original.lo), "circle " + label)
        if lo == hi:
            delta.intersect(envelope)
            # Box overlap is a cross-check. The rational identity in center()
            # proves equality and s/(1+4Ks) = 1/(1+4K) follows from s=1.
            require(s == ONE, "central s " + label)
        else:
            require(delta.hi < envelope.lo and sharp.hi < uniform.lo,
                    "strict noncentral envelope " + label)
        rows.append({"i": j+1, "x": [str(lo),str(hi)],
                     "weight_derivative": weight_d.report(), "weight_kernel": weight_k.report(),
                     "delta": delta.report(), "sharp_minus_delta": (sharp-delta).report()})
        deltas.append(delta)
        wts.append(weight)
        abscissas.append(x)

    gaps = []
    for j in range((n-1)//2):
        gap = deltas[j+1]-deltas[j]
        require(gap.lo > 0,f"strict radial order n={n}, index={j+1}")
        gaps.append(gap)
    for j in range(n//2):
        require(wts[j] == wts[-1-j] and deltas[j] == deltas[-1-j], f"mirror n={n}")
    # Evaluate moments 0 through 2n-1, including odd degrees, at all nodes.
    terms = list(wts)
    for k in range(2*n):
        moment = Box(sum(b.lo for b in terms),sum(b.hi for b in terms))
        target = Fraction(0) if k%2 else Fraction(2,k+1)
        require(moment.lo*target.denominator <= SCALE*target.numerator
                <= moment.hi*target.denominator, f"moment n={n}, k={k}")
        terms = [term*x for term,x in zip(terms,abscissas)]
    center_record["C"] = envelope.report()
    center_record["uniform_minus_C"] = (uniform-envelope).report()
    center_record["maximizing_indices"] = [n//2+1] if n%2 else [n//2,n//2+1]
    center_record["attained_at_node"] = bool(n%2)
    min_gap = min(g.lo for g in gaps) if gaps else None
    return {"n": n, "node_count": len(rows), "moments_through": 2*n-1,
            "strict_adjacent_radial_pairs": len(gaps),
            "minimum_radial_gap_lower_report_units":
                str(min_gap >> (WORK_BITS-REPORT_BITS)) if gaps else None,
            "center": center_record, "nodes": rows}


def coverage(maximum):
    return {"first_stage_degrees": [1,min(32,maximum)],
            "first_stage_nodes": sum(range(1,min(32,maximum)+1)),
            "expansion_degrees": [33,maximum] if maximum > 32 else [],
            "expansion_nodes": sum(range(33,maximum+1)),
            "all_degrees": [1,maximum], "all_nodes": maximum*(maximum+1)//2}


def replay(path, maximum):
    raw = path.read_bytes()
    data = json.loads(raw)
    require(maximum > 0 and data["coverage"] == coverage(maximum), "requested coverage")
    require(data["arithmetic"] == metadata(), "arithmetic metadata")
    require(len(data["degrees"]) == maximum, "missing degree")
    for n,record in enumerate(data["degrees"],1):
        brackets = [tuple(int(v) for v in node["x"]) for node in record["nodes"]]
        reconstructed = certify_degree(n,brackets)
        require(record == reconstructed, f"record mismatch n={n}")
    return hashlib.sha256(raw).hexdigest()


# This audit uses no Box operations, Rodrigues coefficients, derivative weights,
# Christoffel kernels, or Machin pi bounds from the primary checker.
def scaled_bonnet(n, t, bits, second=False):
    """Exact P_n and, if requested, H_n and P_{n-1} at t/2**bits."""
    unit = 1 << bits
    p0, p1 = 1, t
    h0, h1 = 0, unit
    denominator = unit
    for k in range(1,n):
        first = (2*k+1)*t
        back = k*k << (2*bits)
        p0, p1 = p1, first*p1-back*p0
        if second:
            h0, h1 = h1, first*h1-back*h0
        denominator *= (k+1)*unit
    if second:
        return p0, denominator//(n*unit), h1, denominator
    return p1


def independent_pi():
    # tan(atan(1/2)+atan(1/3)) = 1; each positive angle is below pi/4.
    bounds = []
    for q in (2,3):
        upper = sum((Fraction((-1)**j, (2*j+1)*q**(2*j+1))
                     for j in range(121)), Fraction(0))
        bounds.append((upper-Fraction(1,243*q**243),upper))
    denominator = 1 << 232
    lo = 4*sum(pair[0] for pair in bounds)
    hi = 4*sum(pair[1] for pair in bounds)
    return (Fraction((lo*denominator).__floor__(),denominator),
            Fraction((hi*denominator).__ceil__(),denominator))


def cardinal_weight(n, lo, hi, bits):
    """Bound the integral of the cardinal polynomial by Markov's inequality."""
    midpoint_bits = bits+1
    p, dp, h, dh = scaled_bonnet(n,lo+hi,midpoint_bits,second=True)
    radius = Fraction(hi-lo,1 << midpoint_bits)
    # Round only the exact midpoint evaluations, before applying derivative bounds.
    grid = 1 << 232
    def widen(value, denominator, error):
        lower = (value*grid)//denominator
        upper = -((-value*grid)//denominator)
        return Fraction(lower,grid)-error, Fraction(upper,grid)+error
    pmin,pmax = widen(p,dp,(n-1)**2 * radius)
    hmin,hmax = widen(h,dh,n*n*(n-1)**2 * radius)
    if pmax < 0:
        pmin,pmax = -pmax,-pmin
        hmin,hmax = -hmax,-hmin
    require(min(pmin,hmin) > 0, "cardinal weight sign")
    sqden = 1 << (2*bits)
    smin = 1-Fraction(max(lo*lo,hi*hi),sqden)
    smax = 1-Fraction(min(lo*lo,hi*hi),sqden)
    return 2*smin*hmin/(n*pmax), 2*smax*hmax/(n*pmin), smin, smax


def independent_audit(path, maximum):
    data = json.loads(path.read_bytes())
    require(len(data["degrees"]) == maximum >= 1, "independent degree count")
    root_bits = int(data["arithmetic"]["root_bits"])
    report_scale = 1 << int(data["arithmetic"]["reported_bits"])
    pi_min,pi_max = independent_pi()
    def enclosed(interval, values):
        return int(interval[0]) <= values[0]*report_scale <= values[1]*report_scale <= int(interval[1])
    for n,record in enumerate(data["degrees"],1):
        nodes = record["nodes"]
        require(n == record["n"] == len(nodes), "independent coverage")
        kappa = Fraction(2*n+1,2)
        b = Fraction(comb(2*(n//2),n//2),4**(n//2))
        if n%2:
            amp = 2*kappa/(n*b)**2
            rmin,rmax = amp/pi_max,amp/pi_min
        else:
            amp = kappa*b*b/2
            rmin,rmax = amp*pi_min,amp*pi_max
        cmin,cmax = 1-rmax*rmax,1-rmin*rmin
        require(enclosed(record["center"]["C"],(cmin,cmax))
                and 0 < cmin <= cmax < 1/(1+4*kappa**2), "independent center")
        last_root = -(1 << root_bits)
        defect_bounds = []
        for j,node in enumerate(nodes,1):
            lo,hi = map(int,node["x"])
            label = f" n={n} i={j}"
            require(j == node["i"] and last_root < lo <= hi < (1 << root_bits),
                    "independent root order" + label)
            last_root = hi
            if lo == hi:
                require(lo == 0 and n%2 and j == (n+1)//2
                        and scaled_bonnet(n,lo,root_bits) == 0, "independent zero" + label)
            else:
                require(lo*hi > 0 and hi-lo == 1
                        and scaled_bonnet(n,lo,root_bits)*scaled_bonnet(n,hi,root_bits) < 0,
                        "independent root signs" + label)
            wmin,wmax,smin,smax = cardinal_weight(n,lo,hi,root_bits)
            for name in ("weight_derivative","weight_kernel"):
                require(enclosed(node[name],(wmin,wmax)), "independent " + name + label)
            dmin = smin-(kappa*wmax/pi_min)**2
            dmax = smax-(kappa*wmin/pi_max)**2
            sharpmin = smin/(1+4*kappa**2*smin)
            sharpmax = smax/(1+4*kappa**2*smax)
            require(enclosed(node["delta"],(dmin,dmax))
                    and enclosed(node["sharp_minus_delta"],(sharpmin-dmax,sharpmax-dmin)),
                    "independent reported defects" + label)
            require(0 < dmin <= dmax < sharpmin <= sharpmax <= 1/(1+4*kappa**2)
                    < 1/(4*kappa**2), "independent strict bounds" + label)
            if lo != hi:
                require(dmax < cmin, "independent strict envelope" + label)
            else:
                require(wmin <= amp/kappa <= wmax, "independent odd central weight" + label)
            defect_bounds.append((dmin,dmax))
        for j in range((n-1)//2):
            require(defect_bounds[j][1] < defect_bounds[j+1][0], "independent radial order")
        require(defect_bounds == defect_bounds[::-1], "independent mirror symmetry")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("certificate",nargs="?",type=Path,default=DEFAULT_PATH)
    parser.add_argument("--expect-max",type=int,default=DEFAULT_MAX)
    parser.add_argument("--independent-only",action="store_true",
                        help="audit via cardinal integration, exact Bonnet values and separate pi bounds")
    args = parser.parse_args()
    start = perf_counter()
    if args.independent_only:
        independent_audit(args.certificate,args.expect_max)
        digest = hashlib.sha256(args.certificate.read_bytes()).hexdigest()
        mode = "Independent cardinal-polynomial audit"
    else:
        digest = replay(args.certificate,args.expect_max)
        mode = "Exact replay"
    elapsed = perf_counter()-start
    print(f"{mode}: degrees 1..{args.expect_max}, {coverage(args.expect_max)['all_nodes']} nodes, {elapsed:.3f} s.")
    print(f"SHA256 {digest}  {args.certificate.name}")


if __name__ == "__main__":
    main()
