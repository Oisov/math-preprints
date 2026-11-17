"""Run the book's certificates and compare with the values printed in the book.

Usage: python3 run_all.py [--skip-arb]
The Arb scripts need python-flint, several scripts need NumPy, and the
symbolic checks need SymPy. With --skip-arb the Arb jobs are skipped.
Any skipped, missing, or failed job makes the runner exit with status 1.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (description, script, args, needs_arb, check) -- check(stdout) -> bool
JOBS = [
    ("Prop 3.8(3): C0 > 2pi + 2.875e-7", "C0/lower.py", [], False,
     lambda o: "Exact interval sign: positive" in o
     and float(re.search(r"Lower excess above 2pi: (\S+)", o).group(1)) > 2.875e-7),
    ("Prop 3.8(3): C0 < 2pi + 1e-3", "C0/upper.py", [], False,
     lambda o: float(re.search(r"Final C0 excess upper: (\S+)", o).group(1)) < 1e-3),
    ("Remark 5.20: certified spectral gap", "spectral-gap/floquet_gap.py", [], False,
     lambda o: o.strip().splitlines()[-1].startswith("PASS")),
    ("Thm 2.9: local constant, supplementary small-row bound", "local-constant/small_sigma.py", [], True,
     lambda o: "PASS" in o),
    ("Thm 2.9: local constant, 268 cells", "local-constant/cells.py",
     ["0.01", "2", "1.02", "1.005"], True,
     lambda o: float(re.search(r"WORST \(\S+, (\S+)\)", o).group(1)) >= 0.17843502),
    ("Prop 9.14(1): tail block <= 0.27085689", "explicit-bounds/tail_block.py",
     ["2", "2000"], True,
     lambda o: float(re.search(r"certified Schur bound (\S+)", o).group(1)) <= 0.27085689),
    ("Prop 9.14(2): kappa^2 <= 9.86343 < pi^2", "explicit-bounds/primes_below_1e216.py",
     ["890"], True,
     lambda o: float(re.search(r"kappa\^2<= (\S+)", o).group(1)) <= 9.86343),
    ("Prop 9.14(3): C_1, C_2, C_3", "explicit-bounds/first_d_primes.py",
     ["1e16", "1", "2", "3"], True,
     lambda o: o.count("C_d <=") == 3),
    ("Prop 9.14(3): C_4, ..., C_7", "explicit-bounds/first_d_primes.py",
     ["1e10", "4", "5", "6", "7"], True,
     lambda o: o.count("C_d <=") == 4),
    ("Prop 9.14(3): pi*_2", "explicit-bounds/pi_star_2.py", [], True,
     lambda o: "pi*_2 in" in o),
    ("Prop 9.14(3): C_2 >= 1.54792", "explicit-bounds/c2_lower.py", ["8192"], True,
     lambda o: float(re.search(r"C_2 >= (\S+)", o).group(1)) >= 1.54792
     and float(re.search(r"\|\|q\|\|_1 <= (\S+)", o).group(1)) <= 1.0005030),
    ("Prop 4.24: two-atom phase integral > 17/100 > 1/A", "positive-nehari/two_atom_phase.py", [], True,
     lambda o: "phase integral > 17/100" in o),
    ("Thm 5.35: zeta_R(1+t) - 1 <= c_R t^(-1/2)", "eigenvalues-mod4/zeta_mod4.py", [], True,
     lambda o: "CERTIFIED" in o),
    ("Thm 6.19 (Lemmas 6.20-6.22): unimodality bounds and convexity",
     "bergman-unimodality/unimodality.py", [], True,
     lambda o: "ALL CHECKS PASSED" in o
     and float(re.search(r"N\(19/10\) <= (\S+)", o).group(1)) < 1.2313
     and float(re.search(r"N\(13/5\) <= (\S+)", o).group(1)) < 1.3438
     and float(re.search(r"N\(3\) >= (\S+)", o).group(1)) > 1.6031
     and "Phi_q''(alpha) > 0" in o),
    ("Prop 8.10: Phi < 0 for 194 <= n <= 3998", "clipped-gaussian/clipped_finite.py", [], True,
     lambda o: "certified for 194 <= n <= 3998" in o and "N=3999" in o
     and float(re.search(r"bound (\S+) at n=194", o).group(1)) <= -0.01165),
    ("Thm 9.15: C_3 > 1.599 > 1.5624 > pi*_3", "three-prime/pi3_upper.py", [], True,
     lambda o: "OK: C_3 > 1.5990217" in o),
    ("Thm 8.6, Thm 9.2: symbolic identities (sympy)", "symbolic/symbolic_checks.py", [], "sympy",
     lambda o: "ALL OK" in o),
]


def main():
    skip_arb = "--skip-arb" in sys.argv
    if not skip_arb:
        try:
            import flint  # noqa: F401
        except ImportError:
            print("python-flint not found; running exact-arithmetic certificates only")
            skip_arb = True
    try:
        import sympy  # noqa: F401
        have_sympy = True
    except ImportError:
        print("sympy not found; skipping the symbolic checks")
        have_sympy = False
    passed = 0
    skipped = 0
    for desc, script, args, arb, check in JOBS:
        job = f"{desc} [{script}]"
        path = HERE / script
        if not path.is_file():
            print(f"  MISSING  {job}")
            continue
        if (arb is True and skip_arb) or (arb == "sympy" and not have_sympy):
            skipped += 1
            print(f"  SKIPPED  {job}")
            continue
        t0 = time.monotonic()
        try:
            p = subprocess.run([sys.executable, str(path), *args],
                               capture_output=True, text=True, cwd=path.parent)
        except OSError as exc:
            print(f"  FAIL     {job}: {exc}")
            continue
        try:
            good = p.returncode == 0 and check(p.stdout)
        except (AttributeError, IndexError, ValueError):
            good = False
        passed += bool(good)
        print(f"  {'PASS' if good else 'FAIL':7} {time.monotonic() - t0:7.1f} s  {job}")
        if not good:
            for line in (p.stdout[-2000:] + "\n" + p.stderr[-2000:]).splitlines():
                print(f"    | {line}")
    failed = len(JOBS) - passed - skipped
    print(f"{passed} passed, {skipped} skipped, {failed} failed or missing")
    if passed == len(JOBS):
        print("ALL OK")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
