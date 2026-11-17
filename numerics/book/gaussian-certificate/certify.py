"""Combine rigor.json and samples_*.json into the final probabilistic certificate.

Usage: python certify.py samples_SEED_NB.json [log10(1/delta) per stage, default 15]
Every quantity below is an upper bound computed in exact rational arithmetic
(Fractions), except square roots/logs which are rounded upward explicitly.
"""
import sys, json, math, os
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
u = Fr(1, 2 ** 53)
eta = Fr(1, 2 ** 1074)


def gam(n):
    return n * u / (1 - n * u)


def sqrt_up(x):
    x = Fr(x)
    sc = 1 << 200
    return Fr(math.isqrt(-((-x.numerator * sc * sc) // x.denominator)) + 1, sc) if x > 0 else Fr(0)


def ln10_up():
    z = Fr(9, 11)
    return 2 * (sum(z ** (2 * j + 1) / (2 * j + 1) for j in range(100))
                + z ** 201 / (201 * (1 - z * z)))


def float_bound(x, *, upper=True):
    rounded = float(x)
    if (upper and rounded < x) or (not upper and rounded > x):
        return math.nextafter(rounded, math.inf if upper else -math.inf)
    return rounded


def main():
    R = json.load(open(os.path.join(HERE, 'rigor.json')))
    S = json.load(open(sys.argv[1] if os.path.isabs(sys.argv[1]) else os.path.join(HERE, sys.argv[1])))
    kd = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    m, k = R['m'], R['k']
    M = Fr(R['M_upper']); alpha = Fr(R['alpha_upper'])
    num_lo = Fr(R['numerator'][0]); pi_hi = Fr(R['pi'][1]); trBG_hi = Fr(R['trBG'][1])
    EF = Fr(R['E_frob_upper']); DF = Fr(R['Ld_minus_Lt_frob_upper']); LdF = Fr(R['Ld_frob_upper'])
    e_ell = Fr(R['ell_table_error_upper'])
    n = S['n']
    # One product, at most m-2 additions per real norm, and one final addition.
    gmax = sqrt_up((Fr(S['max_gnorm2']) + 4 * m * eta) / (1 - u) ** m)
    rho = Fr(S['max_absReD'])
    # The analysis assumes exp(w) and its squared modulus stay normal.
    # w includes one rounded subtraction before and one after max subtraction.
    ell_max = Fr(m // 2) + e_ell
    if (2 * rho + ell_max + e_ell) * (1 + u) ** 2 + 4 * eta >= 350:
        raise ValueError('possible underflow in exp(w)**2')

    # --- floating-point budget per sample (see README)
    epsD = (DF + (gam(m - 1) + 2 * u) * LdF * (1 + u)) * gmax          # ||computed D - Lt g||_2
    dw = e_ell + Fr(301, 100) * u * (rho + ell_max) + 16 * u                 # per-coordinate log perturbation
    eps_lip = 8 * M * (epsD + sqrt_up(m) * dw)
    eps_eval_one = Fr(101, 100) * (m * alpha * (3 * gam(m) + 5 * gam(k * k + 3)) + M * (gam(m + 2) + 4 * u))
    eps = eps_lip + 4 * eps_eval_one + Fr(1, 2 ** 900)
    # --- exact sums, with the rounding of math.fsum accounted
    def sum_upper(key):
        # Widen the rounded error allowance itself and cover subnormal batch sums.
        err = (Fr(S[key + '_err']) + eta) / (1 - u) + S['nbatches'] * eta
        return Fr(*S[key]) + err

    sX = sum_upper('sX')
    sX2 = sum_upper('sX2')
    sabs = sum_upper('sabsX')
    meanX = sX / n + eps
    # sX2 sums the rounded products fl(Xhat * Xhat).
    m2 = sX2 / ((1 - u) * n) + eta + 2 * eps * sabs / n + eps * eps
    # --- stage 1: E X^2 <= sbar, 0 <= X^2 <= (2M)^2
    assert kd > 0
    l1 = kd * ln10_up(); l2 = l1
    Rb = 2 * M
    kap = sqrt_up(2 * l1 / n)
    x = (Rb * kap + sqrt_up(Rb * Rb * kap * kap + 4 * m2)) / 2
    sbar = x * x
    # --- stage 2: one-sided Bernstein, Var X <= sbar, mu - X <= b = 3M (X lies in [-M, 2M])
    b = 3 * M
    a = 2 * l2 * b / 3
    ustat = (a + sqrt_up(a * a + 8 * n * l2 * sbar)) / (2 * n)
    # --- covariance coupling
    W2 = sqrt_up(2 * sqrt_up(m - 1) * EF)
    coup = 8 * M * W2
    N_up = meanX + ustat + coup + trBG_hi
    thr = num_lo / pi_hi
    out = dict(n=n, failure_probability_upper=f'2e-{kd}', eps_per_sample=float_bound(eps),
               mean_X_upper=float_bound(meanX), second_moment_upper=float_bound(m2), sbar=float_bound(sbar),
               u_stat=float_bound(ustat), coupling=float_bound(coup), N_upper=float_bound(N_up), threshold=float_bound(thr, upper=False),
               margin=float_bound(thr - N_up, upper=False), certified=bool(N_up < thr),
               ratio_lower=float_bound(num_lo / N_up, upper=False))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'certificate.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
