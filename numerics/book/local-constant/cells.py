"""Certify the Schur rows for the prime-2-exact Hellinger kernel on (0, 2)."""

from bisect import bisect_right
import sys

from flint import arb, ctx

ctx.prec = 64
DELTA = 2.0
BETA = arb(3) / 10
LOG_TWO = arb(2).log()


def grid(start, stop, ratio):
    points = [start]
    while points[-1] < stop:
        endpoint = min(points[-1] * ratio, stop)
        if endpoint <= points[-1]:
            raise ValueError("grid ratio does not advance the endpoint")
        points.append(endpoint)
    # The binary64 numbers define the partition and are exact inputs to Arb.
    return list(map(arb, points))


def fourth_root(x):
    return x.sqrt().sqrt()


def prime_coordinate(t):
    return (-(arb(1) / 2 + t) * LOG_TWO).exp()


def prime_factor(a, b):
    return fourth_root((1 - a * a) * (1 - b * b) / (1 - a * b)**2)


def main(s0, s1, row_ratio, integration_ratio):
    assert 0 < s0 < s1 <= DELTA
    rows = grid(s0, s1, row_ratio)
    offsets = grid(s0, 2 * DELTA, integration_ratio)
    zeta_values = [(1 + offset).zeta().sqrt() for offset in offsets]
    points = grid(1e-12, DELTA, integration_ratio)
    primes = [prime_coordinate(t) for t in points]
    eps = points[0]
    near_zero = (4 * fourth_root(eps / 2) * fourth_root(1 + 7 * eps / 6 + eps**2 / 3)
                 * (BETA * eps).exp())

    cells = []
    for left, right, a_left, a_right in zip(points, points[1:], primes, primes[1:]):
        weight = 2 * (right.sqrt() - left.sqrt()) * (BETA * right).exp()
        cells.append((left, right, a_left, a_right, fourth_root((1 + 2 * left).zeta()) * weight))

    bound = (arb(1) / 4).gamma()**2 / (2 * arb.pi()).sqrt()
    margins = []
    for lo, hi in zip(rows, rows[1:]):
        a_lo, a_hi = prime_coordinate(lo), prime_coordinate(hi)
        total = near_zero * (1 + lo).zeta().sqrt()
        for left, right, a_left, a_right, factor in cells:
            # Zeta decreases in the offset. Round toward the pole before lookup.
            j = bisect_right(offsets, (lo + left).lower()) - 1
            term = factor * zeta_values[j]
            if right <= lo:
                term *= prime_factor(a_lo, a_right)
            elif hi <= left:
                term *= prime_factor(a_hi, a_left)
            total += term
        row = hi.sqrt() * (-BETA * lo).exp() * fourth_root((1 + 2 * lo).zeta()) * total
        margins.append(((bound - row).lower(), lo))

    margin, start = min(margins)
    scale = 10**8
    digits = int((margin * scale).lower().floor().unique_fmpz())
    assert digits > 0
    integer, fraction = divmod(digits, scale)
    print(f"WORST ({float(start.mid())}, {integer}.{fraction:08d})")


if __name__ == "__main__":
    main(*map(float, sys.argv[1:]))
