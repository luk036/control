r"""
Certify LTI stability with Lyapunov SDPs solved by CVXPY.

Part 1  Analysis  : is a known A stable?  (continuous and discrete time)
Part 2  Synthesis : design a gain K so that A + B K is stable
Part 3  Robust    : certify a whole family A(delta) at once, and show a case
                    where the eigenvalue test on the nominal model is
                    actively misleading.

Why CVXPY instead of ``numpy.linalg.eig``?
------------------------------------------
For a single, exactly known matrix, checking eigenvalues is cheaper.  But
stability is really the *feasibility* of a Lyapunov inequality, and that
statement survives when the model is uncertain or when the dynamics contain
unknowns to be designed.  CVXPY solves it as a semidefinite program (SDP):

    continuous time:  exists P > 0  s.t.  A' P + P A < 0
    discrete time:    exists P > 0  s.t.  A' P A - P < 0

and a valid P is itself a certificate: V(x) = x' P x > 0 with
dV/dt = x'(A'P + PA)x < 0 along every trajectory.

To make the test strict (i.e. to reject marginally stable systems, which have
eigenvalues on the imaginary axis / unit circle) we maximize the decay margin

    t* = max { t : P >= 0, trace(P) = 1, A'P + PA <= -t I }.

The trace normalization fixes the trivial scaling P -> c P.  A system is
strictly stable iff t* > 0, up to a numerical tolerance.

Dependencies: numpy, cvxpy (an SDP-capable solver such as CLARABEL or SCS).
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp

TOL = 1e-6          # numerical tolerance for a strictly positive margin
LMI_MARGIN = 1e-6   # strictness used inside the robust LMI


# --------------------------------------------------------------------------- #
# 1. Stability certificate for one matrix
# --------------------------------------------------------------------------- #
def lyapunov_certificate(A, *, discrete=False, solver=cp.CLARABEL):
    """Test strict stability of x[k+1] = A x[k] (or xdot = A x) via an SDP.

    Returns a dict with keys ``stable`` (bool), ``margin`` (optimal t*) and
    ``P`` (the Lyapunov matrix, or None when no certificate was found).
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]

    P = cp.Variable((n, n), symmetric=True)
    t = cp.Variable()

    residual = (A.T @ P @ A - P) if discrete else (A.T @ P + P @ A)
    constraints = [
        P >> 0,                           # P positive semidefinite ...
        cp.trace(P) == 1,                 # ... with a fixed scale
        residual << -t * np.eye(n),       # residual <= -t I  (an LMI)
    ]
    problem = cp.Problem(cp.Maximize(t), constraints)

    try:
        problem.solve(solver=solver)
    except cp.SolverError:
        return {"stable": False, "margin": -np.inf, "P": None}

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        # No certificate exists -> the system cannot be stable.
        return {"stable": False, "margin": -np.inf, "P": None}

    P_value = (P.value + P.value.T) / 2.0
    margin = float(t.value)
    return {"stable": margin > TOL, "margin": margin, "P": P_value}


def spectral_check(A, *, discrete=False):
    """Ground truth used only to cross-check the SDP in this demo."""
    eig = np.linalg.eigvals(np.asarray(A, dtype=float))
    if discrete:
        value = float(np.max(np.abs(eig)))
        return value, value < 1.0          # spectral radius
    value = float(np.max(eig.real))
    return value, value < 0.0              # spectral abscissa


# --------------------------------------------------------------------------- #
# 2. State-feedback synthesis (the LMI is linear in K after Y = K P)
# --------------------------------------------------------------------------- #
def synthesize_state_feedback(A, B, solver=cp.CLARABEL):
    """Find K such that A + B K is Hurwitz.

    With Y = K P the closed-loop Lyapunov inequality

        A P + P A' + B Y + Y' B' < 0,   P > 0

    is an LMI in (P, Y); then K = Y P^{-1}.  Minimizing trace(P) is just a
    conditioning heuristic and keeps the certificate well scaled.
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    n, m = A.shape[0], B.shape[1]

    P = cp.Variable((n, n), symmetric=True)
    Y = cp.Variable((m, n))
    closed_loop = A @ P + P @ A.T + B @ Y + Y.T @ B.T

    problem = cp.Problem(
        cp.Minimize(cp.trace(P)),
        [P >> np.eye(n), closed_loop << -np.eye(n)],
    )
    problem.solve(solver=solver)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return None

    K = Y.value @ np.linalg.inv(P.value)
    return K, P.value


# --------------------------------------------------------------------------- #
# 3. Robust stability over a family: one common quadratic Lyapunov function
# --------------------------------------------------------------------------- #
def robust_lyapunov_certificate(A_vertices, *, solver=cp.CLARABEL):
    """Look for one P > 0 such that A'P + PA < 0 for *every* A in a family.

    ``A_vertices`` are the vertices of a polytope of matrices.  Because
    A'P + PA is affine in A, satisfying the LMI at the vertices implies it on
    the whole convex hull.  This is a *sufficient* condition: if it succeeds,
    the family is stable; if it fails, no common quadratic certificate exists
    (which is not by itself a proof of instability).
    """
    A_vertices = [np.asarray(A, dtype=float) for A in A_vertices]
    n = A_vertices[0].shape[0]

    P = cp.Variable((n, n), symmetric=True)
    constraints = [P >> np.eye(n)]
    for A in A_vertices:
        constraints.append(A.T @ P + P @ A << -LMI_MARGIN * np.eye(n))

    problem = cp.Problem(cp.Minimize(0), constraints)
    try:
        problem.solve(solver=solver)
    except cp.SolverError:
        return False, None

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return False, None
    return True, (P.value + P.value.T) / 2.0


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def _short_matrix(A):
    return np.array2string(np.asarray(A), precision=3, suppress_small=True)


def describe(name, A, *, discrete):
    A = np.asarray(A, dtype=float)
    cert = lyapunov_certificate(A, discrete=discrete)
    spectral_value, eigen_verdict = spectral_check(A, discrete=discrete)

    if cert["P"] is not None:
        P = cert["P"]
        residual = (A.T @ P @ A - P) if discrete else (A.T @ P + P @ A)
        residual_max = float(np.max(np.linalg.eigvalsh((residual + residual.T) / 2)))
        residual_txt = f"{residual_max:+.3e}"
        residual_name = "A'PA - P" if discrete else "A'P + PA"
    else:
        residual_txt = "n/a"
        residual_name = "A'PA - P" if discrete else "A'P + PA"

    kind = "discrete" if discrete else "continuous"
    print(f"\n{name}  [{kind}]")
    print(f"  A = {_short_matrix(A)}")
    if discrete:
        print(f"  spectral radius        : {spectral_value:.4f}  -> {'stable' if eigen_verdict else 'unstable'}")
    else:
        print(f"  spectral abscissa      : {spectral_value:+.4f}  -> {'stable' if eigen_verdict else 'unstable'}")
    print(f"  CVXPY decay margin t*  : {cert['margin']:+.3e}   (strict if t* > {TOL:g})")
    print(f"  max eig({residual_name}) : {residual_txt}")
    verdict = "STABLE" if cert["stable"] else "NOT STABLE"
    if not cert["stable"]:
        verdict += "  (unstable, or only marginally stable)"
    print(f"  verdict                : {verdict}")
    print(f"  agrees with eigen-check: {'yes' if cert['stable'] == eigen_verdict else 'NO'}")


# --------------------------------------------------------------------------- #
# Demo sections
# --------------------------------------------------------------------------- #
def analysis_demo():
    print("=" * 72)
    print("Part 1 - stability of a known matrix (eigen-check vs SDP)")
    print("=" * 72)

    # --- continuous time -------------------------------------------------- #
    # eigenvalues -1, -2
    describe("double integrator with damping", [[0.0, 1.0], [-2.0, -3.0]], discrete=False)
    # eigenvalues +1.30, -2.30
    describe("unstable saddle", [[0.0, 1.0], [3.0, -1.0]], discrete=False)
    # eigenvalues +-2j  (marginally stable: margin must be ~0, not > TOL)
    describe("undamped oscillator", [[0.0, 1.0], [-4.0, 0.0]], discrete=False)
    # eigenvalues -0.6 +- 0.8j
    describe("lightly damped oscillator", [[-0.6, 0.8], [-0.8, -0.6]], discrete=False)

    # --- discrete time ---------------------------------------------------- #
    # eigenvalues 0.9, 0.5
    describe("discrete stable", [[0.9, 0.1], [0.0, 0.5]], discrete=True)
    # eigenvalue 1.2 -> unstable
    describe("discrete unstable", [[1.2, 0.0], [0.0, 0.5]], discrete=True)
    # eigenvalues on the unit circle -> marginally stable
    describe("discrete integrator", [[1.0, 0.0], [0.0, 0.5]], discrete=True)


def synthesis_demo():
    print("\n" + "=" * 72)
    print("Part 2 - synthesize a stabilizing gain K (A + B K)")
    print("=" * 72)

    A = np.array([[0.0, 1.0], [1.0, 0.0]])   # eigenvalues +-1
    B = np.array([[0.0], [1.0]])             # controllable
    print(f"\nOpen loop: A = {_short_matrix(A)}, eigenvalues {np.round(np.linalg.eigvals(A), 3)}")

    result = synthesize_state_feedback(A, B)
    if result is None:
        print("No stabilizing gain found (plant not stabilizable).")
        return

    K, P = result
    A_cl = A + B @ K
    print(f"Gain K = {np.round(K, 4)}")
    print(f"Closed-loop A + BK = {_short_matrix(A_cl)}")
    print(f"Closed-loop eigenvalues {np.round(np.linalg.eigvals(A_cl), 4)}")
    print(f"Certificate P = {np.round(P, 4)} (positive definite)")

    check = lyapunov_certificate(A_cl, discrete=False)
    print(f"SDP re-check on A + BK: margin {check['margin']:+.3e} -> "
          f"{'STABLE' if check['stable'] else 'NOT STABLE'}")

    # The same K under +/-30 % actuator-gain uncertainty: one common P must
    # cover both extremes, which is exactly the robust LMI of Part 3.
    robust_ok, _ = robust_lyapunov_certificate([A + 0.7 * B @ K, A + 1.3 * B @ K])
    print(f"Gain margin check, actuator gain in [0.7, 1.3]: "
          f"{'certificate FOUND' if robust_ok else 'NO certificate'}")


def robust_demo():
    print("\n" + "=" * 72)
    print("Part 3 - robust stability: when the nominal eigen-check lies")
    print("=" * 72)

    # ------------------------------------------------------------------ #
    # Case A: the family really is robustly stable -> common P exists.
    # ------------------------------------------------------------------ #
    A0 = np.array([[-1.0, 0.0], [0.0, -2.0]])
    A1 = np.array([[0.0, 0.5], [0.5, 0.0]])
    family = [A0 - A1, A0 + A1]

    print("\nCase A: A(delta) = A0 + delta*A1, |delta| <= 1")
    print(f"  A0 = {_short_matrix(A0)}  (nominal), A1 = {_short_matrix(A1)}")
    _, nominal_stable = spectral_check(A0)
    print(f"  eig(A0) -> {'stable' if nominal_stable else 'unstable'}  (nominal check only)")

    ok, P = robust_lyapunov_certificate(family)
    print(f"  common quadratic Lyapunov certificate: {'FOUND' if ok else 'NOT FOUND'}")
    if ok:
        print(f"  P = {np.round(P, 3)}")
        print("  -> robustly stable for the whole family (not just the nominal A0)")

    # ------------------------------------------------------------------ #
    # Case B: nominal and both vertices are stable, yet the family contains
    # an unstable matrix.  The nominal eigen-check is actively misleading.
    # ------------------------------------------------------------------ #
    V1 = np.array([[-1.0, 5.0], [0.0, -1.0]])
    V2 = np.array([[-1.0, 0.0], [5.0, -1.0]])

    print("\nCase B: A(alpha) = (1-alpha)*V1 + alpha*V2, 0 <= alpha <= 1")
    print(f"  V1 = {_short_matrix(V1)}   eigenvalues {np.round(np.linalg.eigvals(V1), 3)}")
    print(f"  V2 = {_short_matrix(V2)}   eigenvalues {np.round(np.linalg.eigvals(V2), 3)}")
    print("  (nominal model alpha = 0 is V1; *both* vertices pass the eigen-check)")

    # Sweep the family to find the true worst case.
    alphas = np.linspace(0.0, 1.0, 1001)
    abscissas = np.array([
        np.max(np.linalg.eigvals((1.0 - a) * V1 + a * V2).real) for a in alphas
    ])
    worst = int(np.argmax(abscissas))
    worst_alpha, worst_abscissa = float(alphas[worst]), float(abscissas[worst])
    print(f"  sweep: worst member at alpha = {worst_alpha:.3f}, "
          f"spectral abscissa {worst_abscissa:+.4f}")

    ok, P = robust_lyapunov_certificate([V1, V2])
    print(f"  common quadratic Lyapunov certificate: {'FOUND' if ok else 'NOT FOUND'}")
    print("  nominal-only check would have said : STABLE")
    print("  actual answer for the family       : "
          f"{'STABLE' if worst_abscissa < 0 else 'UNSTABLE'} "
          f"(unstable members exist for alpha in about "
          f"({_first_unstable(alphas, abscissas):.2f}, "
          f"{_last_unstable(alphas, abscissas):.2f}))")
    print("  -> eig on the nominal model is NOT a robust-stability proof")


def _first_unstable(alphas, abscissas):
    bad = alphas[abscissas >= 0.0]
    return float(bad[0]) if bad.size else float("nan")


def _last_unstable(alphas, abscissas):
    bad = alphas[abscissas >= 0.0]
    return float(bad[-1]) if bad.size else float("nan")


def main():
    analysis_demo()
    synthesis_demo()
    robust_demo()


if __name__ == "__main__":
    main()
