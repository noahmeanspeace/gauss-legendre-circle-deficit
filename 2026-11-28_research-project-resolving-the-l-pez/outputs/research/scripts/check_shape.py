"""Check divided differences on distinct Legendre scales from a pinned certificate."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter


CERT = Path(__file__).resolve().parents[1] / "certificates" / "results.json"
DIGEST = "def517212246297f39af4fdcb507d203095e13ccfc01f1baef2d09b1ad9d8b8d"
# Squaring any root endpoint is exact on this grid.
UNIT = 1 << 352


def difference(a, b):
    return a[0]-b[1], a[1]-b[0]


def quotient(a, b):
    if b[0] <= 0:
        raise ValueError("knot intervals are not strictly separated")
    corners = [(v*UNIT,w) for v in a for w in b]
    return min(p//q for p,q in corners), max(-((-p)//q) for p,q in corners)


def knots(record):
    nodes = record["nodes"]
    n = record["n"]
    if len(nodes) != n:
        raise ValueError("node count")
    scales, values = [], []
    for row in reversed(nodes[n//2:]):
        lo,hi = map(int,row["x"])
        if not 0 <= lo <= hi < (1 << 176):
            raise ValueError("nonnegative radius required")
        scales.append((UNIT-hi*hi, UNIT-lo*lo))
        low,high = map(int,row["delta"])
        values.append((low << 280,high << 280))
    if len(scales) != (n+1)//2 or any(a[1] >= b[0] for a,b in zip(scales,scales[1:])):
        raise ValueError("distinct increasing scales required")
    return scales, values


def consecutive(record, counts):
    scales, values = knots(record)
    for order in range(1,len(scales)):
        values = [quotient(difference(values[j+1],values[j]),
                           difference(scales[j+order],scales[j]))
                  for j in range(len(values)-1)]
        for lo,hi in values:
            if order % 2 == 0:
                lo,hi = -hi,-lo
            outcome = "certified" if lo > 0 else ("violated" if hi <= 0 else "unresolved")
            counts[order,outcome] += 1


def all_secants(record):
    scales,values = knots(record)
    count = 0
    for j in range(len(scales)):
        for i in range(j):
            lo,hi = quotient(difference(values[j],values[i]),difference(scales[j],scales[i]))
            if not 0 < lo <= hi < UNIT:
                raise ValueError(f"uncertified strict secant bounds: n={record['n']}, knots {i},{j}")
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--higher-secants",action="store_true",
                        help="also check every two-knot slope at orders n=33..128")
    args = parser.parse_args()
    start = perf_counter()
    raw = CERT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("unexpected certificate digest")
    data = json.loads(raw)
    arithmetic = data["arithmetic"]
    if (arithmetic["root_bits"],arithmetic["reported_bits"]) != (176,72):
        raise ValueError("unexpected certificate scaling")
    degrees = data["degrees"]
    if [r["n"] for r in degrees] != list(range(1,129)):
        raise ValueError("degree coverage")
    counts = Counter()
    for r in degrees[:32]:
        consecutive(r,counts)
    print("n=1..32, consecutive distinct scales: order certified/unresolved/violated")
    for d in range(1,16):
        outcomes = tuple(counts[d,key] for key in ("certified","unresolved","violated"))
        expected = sum(max(0,(n+1)//2-d) for n in range(1,33))
        if sum(outcomes) != expected or outcomes[2] or (d <= 3 and outcomes[1]):
            raise ValueError(f"failed order {d}: {outcomes}, expected {expected} windows")
        print(d,*outcomes)
    if args.higher_secants:
        total = sum(all_secants(r) for r in degrees[32:])
        print(f"n=33..128: 0 < slope < 1 on all {total} distinct two-knot pairs.")
    print(f"Elapsed {perf_counter()-start:.3f} s")


if __name__ == "__main__":
    main()
