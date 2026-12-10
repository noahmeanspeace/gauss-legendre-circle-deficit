"""Generate deterministic dyadic witnesses for the Gauss--Legendre circle bounds."""

import argparse
from decimal import Decimal, ROUND_FLOOR, localcontext
import hashlib
import json
from math import cos, pi
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

# The only output beside stdout is the requested certificate.
sys.dont_write_bytecode = True
from verify import DEFAULT_MAX, DEFAULT_PATH, ROOT_BITS, certify_degree, coverage, metadata


def root_brackets(n):
    """Decimal Newton iteration proposes bins. certify_degree checks them exactly."""
    positive = []
    with localcontext() as ctx:
        ctx.prec = (ROOT_BITS*30103)//100000 + 28
        unit = 1 << ROOT_BITS
        for j in range(1,n//2+1):
            x = Decimal.from_float(cos(pi*(j-0.25)/(n+0.5)))
            for _ in range(12):
                previous, current = Decimal(1), x
                for k in range(1,n):
                    previous, current = current, ((2*k+1)*x*current-k*previous)/(k+1)
                correction = current*(1-x*x)/(n*(previous-x*current))
                x -= correction
                if abs(correction)*unit < Decimal("1e-10"):
                    break
            else:
                raise ValueError(f"Newton locator failed at n={n}, j={j}")
            lo = int((x*unit).to_integral_value(rounding=ROUND_FLOOR))
            positive.append((lo,lo+1))
    negative = [(-hi,-lo) for lo,hi in positive]
    middle = [(0,0)] if n%2 else []
    return negative + middle + positive[::-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-n",type=int,default=DEFAULT_MAX)
    parser.add_argument("--output",type=Path,default=DEFAULT_PATH)
    args = parser.parse_args()
    if args.max_n < 1:
        parser.error("--max-n must be positive")
    start = perf_counter()
    degrees = []
    for n in range(1,args.max_n+1):
        degrees.append(certify_degree(n,root_brackets(n)))
        if n % 8 == 0:
            print(f"Certified n <= {n} ({n*(n+1)//2} nodes)",flush=True)
    certificate = {"arithmetic": metadata(), "coverage": coverage(args.max_n), "degrees": degrees}
    # Compact node rows, stable UTF-8 and LF across Windows and Unix.
    raw = (json.dumps(certificate,ensure_ascii=True,separators=(",",":"))+"\n").encode("ascii")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            out.write(raw)
        except BaseException:
            out.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Generation and arithmetic checks: {perf_counter()-start:.3f} s")
    print(f"SHA256 {hashlib.sha256(raw).hexdigest()}  {args.output.name}")


if __name__ == "__main__":
    main()
