# Computations for *Where Nehari's Theorem Survives* (v4)

The table gives the numbers and source labels for the
[PDF at this commit](../../book/where-nehari-survives-v4.pdf).
Run the commands from this directory.

`python3 run_all.py` runs the deterministic checks and reports each job's
status. The exit status is zero only if all jobs pass. The Gaussian
probabilistic check has a separate command below.

## Requirements

- Python 3.10 or later.
- `python-flint==0.9.0` (Arb ball arithmetic) for the scripts marked *Arb*:
  `python3 -m pip install --only-binary=:all: python-flint==0.9.0`.
- The deterministic suite also needs NumPy and SymPy
  (`python3 -m pip install numpy sympy`). The C₀ scripts and
  `spectral-gap/floquet_gap.py` use the standard library.
- Replaying the stored Gaussian summary uses the standard library. Regenerating
  the Gaussian inputs and samples needs NumPy. Regenerating the spectral-gap
  fibre certificates also needs SciPy.

## Certificates

| Book statement | Claim | Script | Arithmetic |
|---|---|---|---|
| Thm 2.9 (`thm:ch2-local`) | Schur rows below Γ(1/4)²/√(2π) on 268 cells from 0.01 to 2, with certified margin at least 0.17843502 | `local-constant/cells.py 0.01 2 1.02 1.005` | Arb |
| Prop 3.8(3) (`prop:ch3c-attained`) | C₀ > 2π + 2.875·10⁻⁷ | `C0/lower.py` (reads `C0/witness.json`) | exact dyadic |
| Prop 3.8(3) (`prop:ch3c-attained`) | C₀ < 2π + 0.000973 < 2π + 10⁻³ | `C0/upper.py` | exact dyadic |
| Prop 4.24 (`prop:ch3-two-atom`) | the phase integral exceeds 17/100 > 1/A, so D(σ) > C₂(σ) | `positive-nehari/two_atom_phase.py` | Arb, with outward-rounded binary64 intervals |
| Remark 5.20 (`rem:ch5-gap`) | σ_ess ∩ (1.89 e^{c_R}, 2.11 e^{c_R}) = ∅ for the period-8 prime set; stored fibre certificates at 129 Bloch nodes and the operator error budget | `spectral-gap/floquet_gap.py` | exact rational |
| Thm 5.35 (`thm:ch5-eigs-mod4`), Cor 5.36 (`cor:ch5-eigs-embedding`) | P ∈ [0.856108, 0.856110], K ≤ 0.45751, c_R ∈ [0.579821, 0.579822], L_R ∈ [4.30012, 4.30014] for R = {p ≡ 1 mod 4}; both scalar inequalities of the proof | `eigenvalues-mod4/zeta_mod4.py` | Arb |
| Lemmas 6.20 and 6.21 (`lem:ch6-unimodal-numbers`, `lem:ch6-unimodal-ends`) for conditional Thm 6.19 (`thm:ch6-unimodality`) | N(19/10) < 1.2313, N(13/5) < 1.3438 (Schur tests, 2291 cells each), N(3) > 1.6031 (Rayleigh quotient), Λ_{8/5} > 1.5169; the two slope inequalities | `bergman-unimodality/unimodality.py` | Arb, with directed binary64 sums |
| Lemma 6.22 (`lem:ch6-unimodal-pointwise`) for conditional Thm 6.19 (`thm:ch6-unimodality`) | Φ_q''(α) > 0 for α ∈ [8/5, 3], 10⁻⁴⁰ ≤ q ≤ 8, on the boxes of the stored tree `convex_tree.json` (regenerate with `make_convex_tree.py`) | `bergman-unimodality/unimodality.py` | Arb |
| Props 8.9 and 8.10 (`prop:ch8-clipped-large`, `prop:ch8-clipped-finite`) for Prop 8.7 (`prop:ch8-clipped-failure`) | Φ/(2^{n−1}K₋³) ≤ −0.01165 for 194 ≤ n ≤ 3998 on the 11 blocks in `clipped_blocks.json` (regenerate with `make_blocks.py`); the large-n bound starts at N = 3999 | `clipped-gaussian/clipped_finite.py` | Arb |
| Thm 8.6 (`thm:ch8-generator`), Thm 9.2 (`thm:ch9-rect`) | the displayed polynomial identities and their signs | `symbolic/symbolic_checks.py` | exact symbolic |
| Prop 9.14(1) (`thm:ch9-finite`) | tail block ‖A′‖ ≤ 0.27085689 | `explicit-bounds/tail_block.py 2 2000` | Arb |
| Prop 9.14(2) (`thm:ch9-finite`) | primes ≤ 10²¹⁶, κ² ≤ 9.86343 < π² | `explicit-bounds/primes_below_1e216.py 890` | Arb |
| Prop 9.14(3) (`thm:ch9-finite`) | C_d ≤ 1.19914, 1.58582, 1.72142 (d = 1, 2, 3) | `explicit-bounds/first_d_primes.py 1e16 1 2 3` | Arb |
| Prop 9.14(3) (`thm:ch9-finite`) | C_d ≤ 1.80494, 1.84758, 1.88301, 1.90873 (d = 4, …, 7) | `explicit-bounds/first_d_primes.py 1e10 4 5 6 7` | Arb |
| Prop 9.14(3) (`thm:ch9-finite`) | 1.4578430 ≤ π*₂ ≤ 1.4579223 | `explicit-bounds/pi_star_2.py` | Arb |
| Prop 9.14(3) (`thm:ch9-finite`) | C₂ ≥ 1.54792 and ‖q‖₁ ≤ 1.0005030 for the witness in `explicit-bounds/c2_witness.json` | `explicit-bounds/c2_lower.py 8192` | Arb, with a priori IEEE rounding bounds |
| Thm 9.15 (`thm:ch9-three-prime`) | C₃ > 1.5990217 > 1.599; ‖T‖ ≤ 1.56179569435114 by Schur's test with the weights in `schur_weights.json` (regenerate with `make_weights.py`), ‖E‖ < 0.000529, π*₃ < 1.56232458 < 1.5624 | `three-prime/pi3_upper.py` | Arb with exact dyadic weights |
| Remark 11.10 (`rem:ch9-certificate`) | Gaussian norm ≤ 0.3179616 and Gaussian constant ≥ 3.1450, with failure probability ≤ 2·10⁻³⁰ under the model below | `gaussian-certificate/certify.py samples_20261008_5000.json 30` | exact rational error budget applied to binary64 samples |

For Theorem 2.9 the proof handles the small rows analytically.
`local-constant/small_sigma.py` provides a supplementary check of an
alternative margin at σ = 1/100.

## Regenerating the spectral-gap certificate

`run_all.py` checks the stored fibre certificates in `spectral-gap/floquet_gap.json`.
To regenerate them from scratch (Arb entry enclosures, exact dyadic LDL
inertia and residual bounds; needs python-flint, numpy and scipy):

```
cd spectral-gap
python3 regenerate.py --nodes all
```

This takes about 40 s per node, 129 nodes; `--nodes` also accepts a
comma-separated list, so the run can be split over several processes.
To check exact agreement with the stored rows, add `--compare`. This requires
binary64 results identical to those of the original run.

## The Gaussian probabilistic certificate

The stored summary of 100 million samples gives an upper bound of 0.3179616
on the candidate's Gaussian norm and a lower bound of 3.1450 on the Gaussian
constant, with failure probability at most 2·10⁻³⁰ under the model below.
Recalculate the bounds from the summary without sampling again.

```
cd gaussian-certificate
python3 certify.py samples_20261008_5000.json 30   # -> certificate.json
```

The confidence statement models the sampler's output as independent standard
normal draws rounded to binary64 and independent uniform anchors. The
candidate must be fixed independently of these draws. The actual sampler uses
NumPy's PCG64 and its normal generator with seed 20261008, the run date. The
bound is conditional on this sampling model and the arithmetic assumptions
below. Regeneration takes about 40 minutes on 16 cores. NumPy streams can
change across versions, and arithmetic kernels can vary by platform.

```
python3 rigor.py                            # -> rigor.json, Ld.npy, ell.npy
python3 sample.py 20261008 5000             # -> samples_20261008_5000.json
python3 certify.py samples_20261008_5000.json 30
python3 crosscheck.py 20261008 20000         # optional extended-precision comparison
```

`candidate.json` holds the fixed quadratic as exact binary64 data.
`freeze_candidate.py` produced it from optimizer output outside this folder.
`run_20261008.log` records the sampling run. `certificate.json` gives the
bounds computed from the stored summary.

### Error bounds

Let B = VAVᵀ and M be the upper bound on m‖B‖₍F₎ in `rigor.json`.
For a uniform anchor j the bounded mixture formula evaluates the quadratic
at Rᵢ = sech((tᵢ−tⱼ)/2) exp(Dᵢ), after dropping a common factor. For the
same sample, f = m|RᵀBR|/‖R‖² lies in [0, M] and the control
c = mR*BR/‖R‖² lies in [−M, M]. The exact control mean for the target
covariance is tr(BG). The residual X = f−c lies in [−M, 2M], so
μ−X ≤ 3M for μ = E X.

The real and imaginary parts of D have covariance Σ/2. For the high-precision
factor Lₜ, the interval calculation bounds the Frobenius error E between
Σ/2 and LₜLₜᵀ. For positive covariance matrices C and K in dimension d,
the squared Frobenius distance of their positive square roots is at most
√d‖C−K‖₍F₎. To see this, use the two eigenbases, bound
(√λ−√ν)² by |λ−ν| in the sum weighted by squared eigenvector overlaps,
and apply Cauchy–Schwarz. Coupling the real and imaginary parts using the
same normal vectors therefore bounds the mean distance of the coupled complex
vectors by √(2√d E). The map from complex log coordinates to R/‖R‖ has
derivative of norm at most 2, by differentiating the exponential and
normalization. Each quadratic on the unit sphere is 2M-Lipschitz, so the
residual is 8M-Lipschitz in the log coordinates.

The floating-point budget assumes round-to-nearest binary64 with gradual
underflow, ordinary rounded dot products and sums (fused operations are
allowed), at most one ulp error for `math.fsum`, at most 4u relative error
for exp and hypot on normal outputs, and at most 4u absolute error for sin
and cos, with u = 2⁻⁵³. The observed maximum squared Gaussian norm is
inflated for one product and up to m−1 additions along each accumulation
path. The bound on the observed real log spread keeps exp(w) and its square
normal after max subtraction. The log-coordinate budget includes the factor
rounding, dot products, Gaussian input rounding, table error and the two
subtractions. It also allows 16u for the complex polar evaluation in log
coordinates. In the quadratic evaluation budget, the dot product errors
are bounded by γₘ‖R‖ times the column norms of V, where γᵣ = ru/(1−ru).
The quadratic contractions use at most k²+3 operations per path, with
absolute terms bounded by ‖R‖² times the weighted column norm product
sum α from `rigor.json`. The denominator uses squared norms and at most
m+2 operations per path. Max subtraction leaves a coordinate of modulus one
before rounding, so the denominator stays close to or above one and the
remaining subnormal rounding errors in the arithmetic are covered by the
absolute allowance in `certify.py`. The empirical second moment corrects
for the rounded products in the recorded sum of X̂² as well as the
per-sample residual error.

For the first confidence stage put Y = X² and s = E Y under the approximate
covariance. Since 0 ≤ Y ≤ (2M)², using exp(−z) ≤ 1−z+z²/2 for z ≥ 0 gives
P(s−Ȳ ≥ t) ≤ exp(−nt²/(2(2M)²s)). Inverting this bound at failure
probability 10⁻³⁰ yields the upper bound on s used in the second stage.
One-sided Bernstein then bounds μ−X̄ using Var X ≤ s and μ−X ≤ 3M.
A union bound gives the stated failure probability. The final expectation
bound adds the control mean and covariance coupling allowance.
