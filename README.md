# LTI Stability with CVXPY

[![CI](https://github.com/luk036/control/actions/workflows/ci.yml/badge.svg)](https://github.com/luk036/control/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE.txt)

> Certifying continuous- and discrete-time LTI stability with Lyapunov SDPs.

This repository accompanies the presentation
[Certifying LTI Stability with CVXPY](https://luk036.github.io/control/lti_stability.html)
and contains two runnable demos:

- **`lti_stability_cvxpy.py`** — stability analysis, state-feedback synthesis,
  robust stability over a family, and the case where the nominal eigenvalue check
  is actively misleading.
- **`infeasibility_demo_cvxpy.py`** — strict Lyapunov feasibility, Farkas
  certificates of infeasibility, and the limits of what infeasibility proves.

![Lyapunov level sets and trajectories](docs/lyapunov_phase.svg)

## The stability test

For a continuous-time system `xdot = A x`, Lyapunov's theorem says

```text
A is Hurwitz  <=>  there exists P > 0 with A' P + P A < 0.
```

The discrete-time analogue for `x[k+1] = A x[k]` uses `A' P A - P < 0`.
The matrix `P` is a **certificate**: `V(x) = x' P x` decreases along every
trajectory.

To turn the strict inequality into an SDP, maximize a margin `t`:

```text
t* = max  t
     s.t. P >= 0,  trace(P) = 1,  A' P + P A <= -t I.
```

Then `t* > 0` certifies strict stability; `t* ~ 0` means marginal or no strict
decay certificate.  The trace normalization removes the trivial scaling
`P -> c P`.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: . .venv/bin/activate
pip install -e ".[dev]"

python lti_stability_cvxpy.py
python infeasibility_demo_cvxpy.py
pytest
```

The demos print their results and require only `numpy`, `cvxpy`, and an
SDP-capable solver (CLARABEL is used by default).

## What the demos show

### 1. Analysis

Continuous and discrete systems are checked with both `numpy.linalg.eig` and the
SDP.  Stable, unstable, and marginally stable cases are included; the SDP agrees
with the eigenvalue test and returns a certificate `P`.

![Pole map](docs/pole_map.svg)

### 2. Synthesis

For state feedback `u = K x`, the closed-loop Lyapunov inequality is bilinear in
`(P, K)`.  With `Q = P^{-1}` and `Y = K Q` it becomes the LMI

```text
A Q + Q A' + B Y + Y' B' < 0,   Q > 0,
```

and the gain is recovered as `K = Y Q^{-1}`.  The demo stabilizes a system with
eigenvalues `+/-1` and also checks a `+/-30%` actuator-gain uncertainty.

### 3. Robust stability

For a family `A(delta) = A0 + sum_i delta_i A_i`, a single common `P` is sought.
Because the LMI is affine in `A`, it is enough to impose it at the vertices.

Case B shows why the nominal eigenvalue check is not a robust proof: both
vertices of a convex family can be stable while an interior member is unstable.
The common-`P` SDP is infeasible, and a sweep finds a positive spectral abscissa
inside the family.

![Case B: spectral abscissa of the convex combination](docs/case_b_abscissa.svg)

### 4. Infeasibility

A solver reporting `INFEASIBLE` only says that no certificate exists in the class
you specified.  The second demo makes this precise with a Farkas dual:

```text
find W >= 0  such that  S = A W + W A' >= 0
                      and trace(S) + eps trace(W) = 1.
```

For any `P` satisfying the primal constraints, the certificate gives

```text
0 <= <S, P - I> + <W, -(A'P + P A) - eps I> = -1,
```

a contradiction, so no feasible `P` exists.  The demo also shows a stable system
whose **diagonal** Lyapunov LMI is infeasible: the infeasibility is real, but it
only rules out diagonal certificates, not stability.

## Slides

The 30-minute presentation is available at
[luk036.github.io/control/lti_stability.html](https://luk036.github.io/control/lti_stability.html).
Its figures are generated from the same systems used by the demos.

## References

- S. Boyd, L. El Ghaoui, E. Feron, and V. Balakrishnan,
  *Linear Matrix Inequalities in System and Control Theory*, SIAM, 1994.
- [CVXPY](https://www.cvxpy.org/) — a Python-embedded modeling language for
  convex optimization.
- [CLARABEL](https://github.com/oxfordcontrol/Clarabel.rs) — interior-point
  solver for conic programs.

## License

MIT — see [LICENSE.txt](LICENSE.txt).
